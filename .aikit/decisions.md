# Decisions

Why this project is built the way it is, oldest first. One entry per decision that changes a
contract, a dependency, a data format or the architecture; IDs are consecutive and never reused.

<!-- Entry format:
### ADR-NNN: <decision in one line>
- **Date**: YYYY-MM-DD
- **Status**: Accepted
- **Context**: <what forced the decision>
- **Decision**: <what was decided>
- **Consequences**: <what follows, including what it costs>
-->

### ADR-001: ForgeBench v1 architecture: staged fast loop over public reasoning/coding slices
- **Date**: 2026-12-11
- **Status**: Accepted
- **Context**: Anvil/Crucible/Thinking-Core gains failed fresh confirmation: selection overfitting on internal surfaces, exhausted single-neuron edit space on 135M, template-mismatch memorization, and dev-only gains (Wave14 LockedTest p=0.18). Speed of editing was not the bottleneck; evidence validity was.
- **Decision**: Python stdlib-only core: Gate-0 spec validation with closed-class registry, append-only attempt ledger with global alpha budget, staged screen (30 items, floor kill) then dev slice then deterministic test confirmation under a 55s watchdog, trace-required reasoning grading plus executed code tests, CALC/repair tool loop as a separate division, cached paired baselines, static leaderboard from result JSON. Backends: scripted fake (pipeline tests, tier=fake) and OpenAI-compatible HTTP (real models). Public slices fetched pinned by hash (GSM8K train=test roles, MBPP screen, HumanEval confirmation-only).
- **Consequences**: Real model gains must beat the tool-assisted baseline on dev and re-confirm on test; weight classes that cannot are recorded no-lever. Training (experts/LoRA) stays async candidate generation; the 60s clock covers edit application plus benchmark. GGUF patching delegates to the Anvil binary as an external long-lived step rather than reimplementation in v1.
