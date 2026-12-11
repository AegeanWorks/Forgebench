# Project Guidelines

Rules for this project only, written by people or AI agents. They add to AIKit's principles and
rank below them: a guideline never overrides a principle (PRINCIPLE-000 R6, PRINCIPLE-001 R4).
Add one with `aikit guideline <name> "<rule>" --source <user|ADR-NNN|person>`, or by
hand as one line below in the form `- **G-NNN** (source): rule`; IDs are never reused.

Persisted state carries a format version. A loader refuses a version it does not support,
without modifying or quarantining that file; older versions migrate when a migration exists.

## Rules
- **G-001** (user): Headline scores come only from public reasoning/coding benchmarks (GSM8K, BBH-procedural, MBPP, HumanEval, BigCodeBench, LiveCodeBench); internal suites are diagnostics only, never merged into a public score.
- **G-002** (user): No candidate claim without instrument qualification (null control exactly 0 deterministic, negative control detected, headroom and serving-template audits) on that slice+backend+mode.
- **G-003** (user): Closed edit classes (single-neuron FFN on SmolLM2-135M) are refused at Gate 0 unless a new hypothesis is recorded; doses are predeclared, never gate-shopped.
- **G-004** (user): Every run (pass, fail, incomplete) enters the append-only attempt ledger and spends alpha; the incumbent is untouched until async full public confirmation.
