# ForgeBench Benchmark Card v1 — public reasoning & coding only

Status: pinned slices below; scores are slice scores, never full-suite
scores. Factual-knowledge suites are excluded by design: knowledge lives
in tools/context, the model is judged on reasoning and code that works.

## Suites (licences verified on provider pages, 2026-12-11)

| suite | licence | full size | pinned slice | slice_hash | role |
|---|---|---|---|---|---|
| GSM8K (openai/gsm8k, main) | MIT | 7,473 train / 1,319 test | train first 120 (`slices/gsm8k-train-120.jsonl`) | `66400796680262e7` | dev/search surface (math reasoning, trace + FINAL marker) |
| MBPP (google-research-datasets/mbpp, full) | CC-BY-4.0 | 974 | train first 60 | `aeef0a3bbfbba8d2` | screen-tier coding (executed tests; entry-point hint appended) |
| HumanEval (openai/openai_humaneval) | MIT | 164 test | test first 20 | `a738ab2fb4487bab` | confirmation only (no train split; search use burns items) |
| GSM8K dev30 held-out (train 600-630) | MIT | — | `3f2c01ae64af71aa` | dev selection slice for scale wave |
| GSM8K test full (1,319) | MIT | 1,319 | `b87274226be63c1a` | async adoption: base 323/1319 (24.5%) -> 1.5B candidate 699/1319 (53.0%), +28.5pp, McNemar p=1.3e-72 |
| MBPP test first 15 | CC-BY-4.0 | — | `be66b236a071b96b` | coding dev comparison slice (entry hint appended) |
| MBPP test first 60 | CC-BY-4.0 | — | `3a1be40225b77b6b` | async: base05 13/60; coder+repair1 22/60 (+15pp, p=0.022) |
| HumanEval test full (164) | MIT | 164 | test 0-163 (`slices/humaneval-test-164.jsonl`) | `5018f8e6e338fa81` | confirmation: coder-1.5B single-shot 92/164 (56.1%) -> stacked entropy+amnesiac 133/164 (81.1%), +25.0pp (41g/0l, p=9.1e-13) |
| MBPP test first 200 | CC-BY-4.0 | 974 | test first 200 | `94404757c32cad48` | confirmation: coder-1.5B single-shot 60/200 (30.0%) -> stacked entropy+amnesiac 91/200 (45.5%), +15.5pp (31g/0l, p=9.3e-10) |

HumanEval grading note (2026-12-18): pinned HumanEval `check(candidate)` tests are now invoked
with `check(<entry_point>)` by both `slice.normalize` (on fetch; hash above includes the call) and
`grade_code` (defensively for older pinned slices). Earlier HumanEval-20 diagnostics that predate
this fix were graded without invoking `check` and are not comparable.

Re-pin reproducibly: `python -m forgebench fetch --dataset <k> --split <s> --count <n> --out <path>`
(writes `<path>.manifest.json` with the same hash). Fetched slice files
are git-ignored; this card + manifests are the committed record.

Async adoption tier (not in the 60 s loop): full GSM8K test (1,319),
HumanEval full (164), BigCodeBench (Apache-2.0, 1,140), LiveCodeBench
(MIT, rolling contest windows). No adoption claim from a slice alone.

## Divisions

- `single-shot`: one generation, trace + FINAL (reasoning) or executed
  tests (code). Comparable to published protocols.
- `tool-assisted`: CALC tool rounds and/or code repair rounds with
  sandbox test feedback; rounds and tool time recorded per item.

## Scoring

- Reasoning: trace required (>= 2 non-empty lines); the answer is the
  FINAL marker when present, otherwise the last number in the reply
  (Anvil number-check semantics — measured 2026-12-11: Qwen2.5-0.5B
  reasons correctly but ignores the marker, scoring 1/30 marker-only).
- Code: generated Python executed with the item tests in a timed
  subprocess (`FORGEBENCH_PASS` sentinel); text similarity never scores.
- Paired vs parent baseline: exact McNemar + Wilson 95% CI; alpha is
  ledger-corrected (0.05/K over all prior verdicts on the same
  parent+class). Blocks at <=5% or >=95% baseline pass are diagnostic only.

## Known limitations

- Slice n is small by design (60 s budget): only large deltas resolve;
  adoption-grade evidence needs the async full suites.
- GSM8K train first-120 is an offset slice, not a random sample; treat
  rates as slice rates.
- MBPP entry-point hint is a harness convention recorded here; it makes
  the screen slice not directly comparable to raw MBPP protocols.
- Fake-backend results (tier `fake`) are pipeline tests, never scores.