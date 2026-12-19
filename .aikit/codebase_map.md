# Codebase Map & Symbol Catalog 🗺️

> **AUTO-GENERATED & VERIFIED BY `aikit update-kb`**
> This document catalogues source modules, types, and exported functions. See Map Coverage for any stack it does not index.
<!-- codebase-map-format: 1 -->

---

## 📊 Codebase Metrics
- **Total Python Modules**: `34`
- **Total Classes**: `32`
- **Total Top-Level Functions**: `105`
- **Total Class Methods**: `94`
- **Total Source Lines**: `3594`

## 🧭 Map Coverage
- **Indexed**: python (`34` module(s))
- **Not indexed by this map**: none (all source languages are indexed)

---

## 📦 Modules & Exported Symbols

### [`demo.py`](demo.py)
> *Headless scripted drive: prints WORLD-DELTA lines, no input, exits 0.*

**Size**: `22` lines

**Functions:**
- `def _parse_seed(argv)`

---

### [`forgebench/__init__.py`](forgebench/__init__.py)
> *ForgeBench: fast public reasoning/coding benchmark for model edits.*

**Size**: `2` lines

---

### [`forgebench/__main__.py`](forgebench/__main__.py)
> *ForgeBench CLI: qualify / baseline / run / bakeoff / fetch / board / ledger / train / harvest.*

**Size**: `330` lines

**Functions:**
- `def make_backend(args)`
- `def load_outcomes(path)`
- `def cmd_qualify(args)`
- `def _concurrency_error(concurrency, tools, repair_rounds, majority_k, amnesiac_repair, entropy_branches)`
- `def cmd_baseline(args)`
- `def cmd_run(args)`
- `def cmd_bakeoff(args)`
- `def cmd_fetch(args)`
- `def cmd_board(args)`
- `def cmd_ledger(args)`
- `def cmd_train(args)`
- `def cmd_harvest(args)`
- `def _emit(payload, out)`
- `def build_parser()`
- `def main(argv)`

---

### [`forgebench/backend.py`](forgebench/backend.py)
> *Model backends: scripted fakes for pipeline tests, HTTP for real models.*

**Size**: `146` lines

**Classes:**
- `class BackendError`
- `class FakeBackend` - *Deterministic scripted backend. Tier is always 'fake' (never a claim).*
  - Method `.__init__(mode, model)`
  - Method `.chat(messages, max_tokens, timeout_s, item, temperature)`
  - Method `.tool_use_mode()`
  - Method `.chat_with_logprobs(messages, max_tokens, timeout_s, item, temperature, top_logprobs)`
  - Method `.complete(prompt, max_tokens, timeout_s, item, temperature)`
- `class HttpBackend` - *OpenAI-compatible chat endpoint (e.g. a local llama.cpp server).*
  - Method `.__init__(base_url, model)`
  - Method `._post(endpoint, payload_dict, timeout_s)`
  - Method `.chat(messages, max_tokens, timeout_s, item, temperature)`
  - Method `.chat_with_logprobs(messages, max_tokens, timeout_s, item, temperature, top_logprobs)`
  - Method `.complete(prompt, max_tokens, timeout_s, item, temperature)`

**Functions:**
- `def calc_reply(text)` - *If text asks for CALC, return the tool reply text, else None.*

---

### [`forgebench/board.py`](forgebench/board.py)
> *Static leaderboard generator: results JSON in, HTML+JSON site out.*

**Size**: `57` lines

**Functions:**
- `def _esc(value)`
- `def build_board(result_paths, out_dir)`

---

### [`forgebench/grade.py`](forgebench/grade.py)
> *Grading: trace-required reasoning answers + executed code tests.*

**Size**: `128` lines

**Functions:**
- `def extract_final(text)`
- `def has_trace(text)`
- `def last_number(text)`
- `def grade_reasoning(item, text)` - *Pass iff a trace exists and the answer matches.*
- `def safe_calc(expr)` - *Evaluate an arithmetic expression with a strict AST whitelist.*
- `def extract_code(text)`
- `def _humaneval_tests(item, tests)`
- `def grade_code(item, text, timeout_s)` - *Execute the model's code plus the item tests in a timed subprocess.*

---

### [`forgebench/ledger.py`](forgebench/ledger.py)
> *Append-only attempt ledger and global alpha budget (R2).*

**Size**: `34` lines

**Classes:**
- `class Ledger`
  - Method `.__init__(path)`
  - Method `.append(record)`
  - Method `.records()`
  - Method `.attempts_for(class_key)` - *K for the alpha budget: every recorded verdict on parent+class.*
  - Method `.alpha_for(class_key)`

---

### [`forgebench/qualify.py`](forgebench/qualify.py)
> *Instrument qualification (Gate 1): audits + determinism repeat check.*

**Size**: `34` lines

**Functions:**
- `def qualify_slice(items, backend, baseline_outcomes, repeat_n)`

---

### [`forgebench/runner.py`](forgebench/runner.py)
> *Staged runner: Gate 0 -> stage-1 screen -> full dev -> verdict. 60 s cap.*

**Size**: `365` lines

**Classes:**
- `class DeadlineExceeded`

**Functions:**
- `def build_messages(item, tools, system_extra)`
- `def ask_item(backend, item, tools, repair_rounds, deadline, per_item_timeout_s, system_extra, temperature, amnesiac_repair)` - *One item, optional CALC tool rounds and code repair rounds.*
- `def grade_item(backend, item, tools, repair_rounds, deadline, per_item_timeout_s, system_extra, majority_k, temperature, amnesiac_repair, entropy_branches, entropy_threshold)`
- `def _majority_ask(backend, item, deadline, per_item_timeout_s, system_extra, majority_k, temperature)` - *Self-consistency: sample until one answer clinches a majority.*
- `def _chunks(items, size)`
- `def screen_order(items)` - *Deterministic family-interleaved order for a stratified stage 1.*
- `def run_candidate(spec, backend, items, baseline_outcomes, ledger, *, budget_s, stage1_n, per_item_timeout_s, tools, repair_rounds, slice_meta, system_extra, majority_k, temperature, concurrency, amnesiac_repair, entropy_branches, entropy_threshold)` - *Run one candidate end to end. Returns the result dict (also ledgered).*
- `def _stage1_kill(rows, baseline)` - *Resolvable-loss floor: >=3 net losses in one family (ADR-126 spirit).*
- `def _median(values)`
- `def run_baseline(backend, items, *, budget_s, per_item_timeout_s, tools, repair_rounds, concurrency)` - *Probe the parent on a slice; returns (outcomes, meta). Baseline runs*

---

### [`forgebench/search.py`](forgebench/search.py)
> *Entropy-triggered tree search, amnesiac repair prompts, and STaR/DPO harvesting.*

**Size**: `229` lines

**Functions:**
- `def token_entropies(logprobs)` - *Shannon entropy per generated token from OpenAI-style logprobs['content'].*
- `def choose_split(entropies, threshold)` - *Return highest-entropy token index meeting threshold, or None.*
- `def branch_alternatives(token_rows, split_index, max_branches)` - *Return (prefix_before_split, [alternative_tokens]) at split_index.*
- `def build_amnesiac_messages(item, err, system_extra)` - *Clean-context repair prompt: drops prior broken code, keeps only problem + runtime err.*
- `def entropy_tree_ask(backend, item, messages, deadline, per_item_timeout_s, max_branches, threshold)` - *Pass-1 with logprobs; on code failure, fork top-k alternatives at peak entropy.*
- `def harvest_pairs(backend, items, out_path, *, repair_rounds, amnesiac_repair, entropy_branches, entropy_threshold, budget_s, per_item_timeout_s)` - *Harvest (prompt, rejected, chosen) preference pairs from search/repair rescues.*

---

### [`forgebench/slice.py`](forgebench/slice.py)
> *Public slice loading, pinning, audits, and fetching (stdlib only).*

**Size**: `132` lines

**Functions:**
- `def load_items(path)`
- `def slice_hash(items)`
- `def distinctness(items)` - *Prompt-distinctness audit (Anvil repeat guard).*
- `def headroom_audit(items, outcomes)` - *Per-family baseline pass rates; ~0%/~100% blocks are diagnostic.*
- `def _rows_url(dataset, config, split, offset, length)`
- `def fetch_rows(dataset_key, split, count, timeout_s)` - *Fetch pinned public rows from the HF datasets server; fail closed.*
- `def normalize(dataset_key, rows)`
- `def fetch_slice(dataset_key, split, count, out_path, timeout_s)`

---

### [`forgebench/spec.py`](forgebench/spec.py)
> *Gate 0: edit-spec legality, closed-class registry, dose discipline.*

**Size**: `114` lines

**Classes:**
- `class SpecError`
- `class EditSpec`
  - Method `.from_dict(data)`
  - Method `.to_dict()`
  - Method `.spec_hash()`
  - Method `.class_key()`
  - Method `.closed_key()`

**Functions:**
- `def channel_for(tensor)`
- `def validate_gate0(spec)` - *Raise SpecError on any Gate-0 violation; return the spec if clean.*

---

### [`forgebench/stats.py`](forgebench/stats.py)
> *Paired statistics: exact McNemar and Wilson intervals (stdlib only).*

**Size**: `51` lines

**Functions:**
- `def mcnemar_exact(gains, losses)` - *Two-sided exact McNemar p-value from discordant pair counts.*
- `def wilson_interval(passed, total, z)` - *95% Wilson score interval for a pass rate.*
- `def compare_outcomes(baseline, candidate)` - *Paired comparison of {item_id: passed} dicts. Returns a stats dict.*

---

### [`forgebench/train_data.py`](forgebench/train_data.py)
> *Training-data builders for the gain wave (H2/H5).*

**Size**: `97` lines

**Functions:**
- `def _clean(text)`
- `def parse_gsm_answer(answer_text)` - *Split a GSM8K solution into (segments, final_answer).*
- `def build_single(item)` - *Chat messages: steps with annotations stripped, then FINAL line.*
- `def build_calc(item, max_calc)` - *Chat messages with CALC tool rounds from the canonical annotations.*
- `def normalize_prompt(text)`
- `def decontaminate(train_items, test_items)` - *Exact normalized-prompt overlap between train and confirmation sets.*
- `def encode_example(tokenizer, messages, max_len)` - *Tokenize chat messages completion-only (rendered-string path, stable*

---

### [`forgebench/training.py`](forgebench/training.py)
> *LoRA training loop for gain-wave candidates (async, offline).*

**Size**: `259` lines

**Functions:**
- `def load_examples(path)`
- `def encode_all(tokenizer, examples, max_len)`
- `def _should_save(step, save_every)`
- `def _window_starts(total, eff_batch, start)`
- `def _bucket_order(order, encoded)` - *Sort a shuffled order by sequence length to cut padding.*
- `def _checkpoint_file(out_dir)`
- `def _to_cpu(value)`
- `def _save_checkpoint(path, payload)`
- `def _load_checkpoint(path)`
- `def make_batch(encoded_slice, pad_id, device)`
- `def train_lora(model_path, examples_path, out_dir, *, epochs, lr, batch_size, max_len, limit, seed, log_every, grad_accum, dtype_name, gradient_checkpointing, threads, attn_implementation, device, save_every, resume, bucket_by_length, max_steps, merge_model)`

---

### [`hf/space/app.py`](hf/space/app.py)
> *ForgeBench Stacked Solver Space: Qwen2.5-Coder-1.5B + Entropy-Tree + Amnesiac Repair.*

**Size**: `134` lines

**Classes:**
- `class RouterBackend`
  - Method `.__init__(base_url, model, token)`
  - Method `._post(endpoint, payload, timeout_s)`
  - Method `.chat(messages, max_tokens, timeout_s, item, temperature)`
  - Method `.chat_with_logprobs(messages, max_tokens, timeout_s, item, temperature, top_logprobs)`
  - Method `.complete(prompt, max_tokens, timeout_s, item, temperature)`

**Functions:**
- `def build_item(problem, tests)`
- `def solve(problem, tests)`

---

### [`hf/space/forgebench/__init__.py`](hf/space/forgebench/__init__.py)
> *ForgeBench: fast public reasoning/coding benchmark for model edits.*

**Size**: `2` lines

---

### [`hf/space/forgebench/backend.py`](hf/space/forgebench/backend.py)
> *Model backends: scripted fakes for pipeline tests, HTTP for real models.*

**Size**: `146` lines

**Classes:**
- `class BackendError`
- `class FakeBackend` - *Deterministic scripted backend. Tier is always 'fake' (never a claim).*
  - Method `.__init__(mode, model)`
  - Method `.chat(messages, max_tokens, timeout_s, item, temperature)`
  - Method `.tool_use_mode()`
  - Method `.chat_with_logprobs(messages, max_tokens, timeout_s, item, temperature, top_logprobs)`
  - Method `.complete(prompt, max_tokens, timeout_s, item, temperature)`
- `class HttpBackend` - *OpenAI-compatible chat endpoint (e.g. a local llama.cpp server).*
  - Method `.__init__(base_url, model)`
  - Method `._post(endpoint, payload_dict, timeout_s)`
  - Method `.chat(messages, max_tokens, timeout_s, item, temperature)`
  - Method `.chat_with_logprobs(messages, max_tokens, timeout_s, item, temperature, top_logprobs)`
  - Method `.complete(prompt, max_tokens, timeout_s, item, temperature)`

**Functions:**
- `def calc_reply(text)` - *If text asks for CALC, return the tool reply text, else None.*

---

### [`hf/space/forgebench/grade.py`](hf/space/forgebench/grade.py)
> *Grading: trace-required reasoning answers + executed code tests.*

**Size**: `128` lines

**Functions:**
- `def extract_final(text)`
- `def has_trace(text)`
- `def last_number(text)`
- `def grade_reasoning(item, text)` - *Pass iff a trace exists and the answer matches.*
- `def safe_calc(expr)` - *Evaluate an arithmetic expression with a strict AST whitelist.*
- `def extract_code(text)`
- `def _humaneval_tests(item, tests)`
- `def grade_code(item, text, timeout_s)` - *Execute the model's code plus the item tests in a timed subprocess.*

---

### [`hf/space/forgebench/search.py`](hf/space/forgebench/search.py)
> *Entropy-triggered tree search, amnesiac repair prompts, and STaR/DPO harvesting.*

**Size**: `229` lines

**Functions:**
- `def token_entropies(logprobs)` - *Shannon entropy per generated token from OpenAI-style logprobs['content'].*
- `def choose_split(entropies, threshold)` - *Return highest-entropy token index meeting threshold, or None.*
- `def branch_alternatives(token_rows, split_index, max_branches)` - *Return (prefix_before_split, [alternative_tokens]) at split_index.*
- `def build_amnesiac_messages(item, err, system_extra)` - *Clean-context repair prompt: drops prior broken code, keeps only problem + runtime err.*
- `def entropy_tree_ask(backend, item, messages, deadline, per_item_timeout_s, max_branches, threshold)` - *Pass-1 with logprobs; on code failure, fork top-k alternatives at peak entropy.*
- `def harvest_pairs(backend, items, out_path, *, repair_rounds, amnesiac_repair, entropy_branches, entropy_threshold, budget_s, per_item_timeout_s)` - *Harvest (prompt, rejected, chosen) preference pairs from search/repair rescues.*

---

### [`hf/space/forgebench/slice.py`](hf/space/forgebench/slice.py)
> *Public slice loading, pinning, audits, and fetching (stdlib only).*

**Size**: `132` lines

**Functions:**
- `def load_items(path)`
- `def slice_hash(items)`
- `def distinctness(items)` - *Prompt-distinctness audit (Anvil repeat guard).*
- `def headroom_audit(items, outcomes)` - *Per-family baseline pass rates; ~0%/~100% blocks are diagnostic.*
- `def _rows_url(dataset, config, split, offset, length)`
- `def fetch_rows(dataset_key, split, count, timeout_s)` - *Fetch pinned public rows from the HF datasets server; fail closed.*
- `def normalize(dataset_key, rows)`
- `def fetch_slice(dataset_key, split, count, out_path, timeout_s)`

---

### [`hf/space/forgebench/stats.py`](hf/space/forgebench/stats.py)
> *Paired statistics: exact McNemar and Wilson intervals (stdlib only).*

**Size**: `51` lines

**Functions:**
- `def mcnemar_exact(gains, losses)` - *Two-sided exact McNemar p-value from discordant pair counts.*
- `def wilson_interval(passed, total, z)` - *95% Wilson score interval for a pass rate.*
- `def compare_outcomes(baseline, candidate)` - *Paired comparison of {item_id: passed} dicts. Returns a stats dict.*

---

### [`inventory.py`](inventory.py)
> *Project-owned UI inventory: one `kind|name|locator` line per control.*

**Size**: `6` lines

---

### [`tests/test_bakeoff.py`](tests/test_bakeoff.py)
> *Bakeoff integration tests.*

**Size**: `40` lines

**Classes:**
- `class BakeoffTests`
  - Method `.test_candidates_share_slice_hash_and_keep_results()`

---

### [`tests/test_bucket_order.py`](tests/test_bucket_order.py)
**Size**: `10` lines

**Classes:**
- `class BucketOrderTests`
  - Method `.test_sorts_by_length()`

---

### [`tests/test_cli_train.py`](tests/test_cli_train.py)
**Size**: `31` lines

**Classes:**
- `class TrainCliTests`
  - Method `.test_defaults()`
  - Method `.test_flags()`

---

### [`tests/test_concurrency.py`](tests/test_concurrency.py)
> *Concurrency: single-shot parallel runs must match the sequential path.*

**Size**: `84` lines

**Classes:**
- `class SlowBackend`
  - Method `.chat(messages, max_tokens, timeout_s, item, temperature)`
- `class ConcurrencyTests`
  - Method `.setUp()`
  - Method `.test_baseline_outcomes_match()`
  - Method `.test_candidate_outcomes_match()`
  - Method `.test_stage1_kill_across_chunks()`
  - Method `.test_baseline_deadline_raises_in_both_paths()`
  - Method `.test_invalid_combinations_raise()`
  - Method `.test_cli_rejects_invalid_concurrency()`

**Functions:**
- `def spec(name)`

---

### [`tests/test_forgebench.py`](tests/test_forgebench.py)
> *ForgeBench v1 tests: pipeline, gates, stats, grading, tools, board.*

**Size**: `223` lines

**Classes:**
- `class StatsTests`
  - Method `.test_mcnemar_known()`
  - Method `.test_compare()`
  - Method `.test_mcnemar_matches_exact_binomial_sum()`
- `class Gate0Tests`
  - Method `.test_q8_dose_power_of_two()`
  - Method `.test_channel_mismatch()`
  - Method `.test_closed_class_refused()`
  - Method `.test_closed_class_with_hypothesis_ok()`
- `class GradeTests`
  - Method `.test_reasoning_trace_required()`
  - Method `.test_safe_calc()`
  - Method `.test_code_exec()`
  - Method `.test_humaneval_check_invoked()`
- `class LedgerTests`
  - Method `.test_alpha_budget()`
- `class SliceTests`
  - Method `.test_fixture_hash_and_distinct()`
  - Method `.test_distinctness_repeated_missing_and_empty_prompts()`
- `class RunnerTests`
  - Method `.setUp()`
  - Method `.test_screen_order_interleaves_sorted_families_until_exhausted()`
  - Method `.test_screen_order_preserves_stage1_floor_and_ledger()`
  - Method `.test_gain_candidate_vs_wrong_baseline()`
  - Method `.test_stage1_kill_wrong_candidate()`
  - Method `.test_deadline_incomplete()`
  - Method `.test_gate0_reject_no_calls()`
  - Method `.test_tool_loop_calc()`
- `class BoardTests`
  - Method `.test_fake_excluded_from_gains()`

**Functions:**
- `def spec(**kw)`

---

### [`tests/test_majority.py`](tests/test_majority.py)
> *Sampled-majority (self-consistency) runner tests.*

**Size**: `29` lines

**Classes:**
- `class MajorityTests`
  - Method `.test_majority_gain()`

---

### [`tests/test_probe_errors.py`](tests/test_probe_errors.py)
> *Per-item probe-error isolation tests.*

**Size**: `41` lines

**Classes:**
- `class FlakyBackend`
  - Method `.chat(messages, max_tokens, timeout_s, item, temperature)`
- `class ProbeErrorTests`
  - Method `.test_item_error_isolated()`
  - Method `.test_candidate_error_isolated()`

---

### [`tests/test_search_and_harvest.py`](tests/test_search_and_harvest.py)
> *Unit tests for entropy-triggered tree search, amnesiac repair, and STaR harvest.*

**Size**: `212` lines

**Classes:**
- `class _ScriptedEntropyBackend`
  - Method `.__init__(first_text, logprobs, completions)`
  - Method `.chat_with_logprobs(messages, max_tokens, timeout_s, item, temperature, top_logprobs)`
  - Method `.complete(prompt, max_tokens, timeout_s, item, temperature)`
- `class _ScriptedAmnesiacBackend`
  - Method `.__init__()`
  - Method `.chat(messages, max_tokens, timeout_s, item, temperature)`
- `class SearchAndHarvestTests`
  - Method `.test_token_entropies_and_split_selection()`
  - Method `.test_entropy_tree_rescues_failed_pass1()`
  - Method `.test_amnesiac_repair_drops_broken_code_on_round2()`
  - Method `.test_build_amnesiac_messages_does_not_leak_ground_truth_tests()`
  - Method `.test_concurrency_rejects_entropy_and_amnesiac()`
  - Method `.test_harvest_writes_preference_pairs()`
  - Method `.test_stacked_entropy_then_amnesiac_fallback()`

---

### [`tests/test_train_cli_guard.py`](tests/test_train_cli_guard.py)
**Size**: `22` lines

**Classes:**
- `class TrainCliGuardTest`
  - Method `.test_missing_model_is_rejected_with_why_and_fix()`

---

### [`tests/test_train_data.py`](tests/test_train_data.py)
> *Gain-wave data builder tests.*

**Size**: `49` lines

**Classes:**
- `class TrainDataTests`
  - Method `.test_parse_annotations()`
  - Method `.test_build_single_and_calc()`
  - Method `.test_decontaminate()`
  - Method `.test_encode_example_stub_tokenizer()`

---

### [`tests/test_training_checkpoint.py`](tests/test_training_checkpoint.py)
**Size**: `25` lines

**Classes:**
- `class TrainingCheckpointTests`
  - Method `.test_save_boundaries()`
  - Method `.test_window_starts()`
  - Method `.test_checkpoint_filename()`

---
