# Forgebench

<!-- aegean:media:start -->
<p align="center"><img src="assets/social-preview.svg" alt="Forgebench social preview" width="100%"></p>
<p align="center"><a href="LICENSE"><img src="https://img.shields.io/badge/license-AL--1.1-2f9e44" alt="License"></a> <a href="https://github.com/AegeanWorks/AIKit"><img src="https://img.shields.io/badge/AIKit-integrated-6f42c1" alt="AIKit Integrated"></a></p>
<!-- aegean:media:end -->


Lightning-fast public reasoning and coding benchmark for model edits: apply an edit and get a verified verdict in under 60 seconds, with tools externalising knowledge.

## ⚡ 30-Second Cold-Start Quick Reference

- **Runtime Prerequisites**: Python 3.10+ (standard library only for the core). Real-model runs additionally need an OpenAI-compatible local model server (e.g. llama.cpp `llama-server`) reachable over HTTP.
- **Canonical Regression Shield Gate**:
```bash
python -m unittest discover -s tests
```
- **Fast loop**: `python -m forgebench run --slice <items.jsonl> --spec <spec.json> --baseline <outcomes.json> --ledger runs/ledger.jsonl --out runs/result.json` — Gate-0 validation, stage-1 screen with floor kill, then the full slice under a 55 s watchdog (60 s hard cap). `python -m forgebench qualify|baseline|bakeoff|fetch|board|ledger|train|harvest` are the other commands; see `docs/USAGE.md`.

### 🛠️ AIKit Commands (run from the AIKit folder)
| Role | Command |
|---|---|
| Status, task and gates | `aikit status forgebench` |
| Phase 4: every gate | `aikit check forgebench` |
| Repair memory and map, then check | `aikit fix forgebench` |
| Resume an interrupted task | `aikit resume forgebench` |

## 📦 What's Inside

```text
forgebench/
├── .github/                  <- Dependabot configuration
├── .gitattributes            <- LF line endings on every platform
├── .gitignore                <- transient AIKit state excluded
├── LICENSE                   <- Aegean License 1.1 (AL-1.1): free personal use
├── COMMERCIAL.md             <- Commercial licensing terms
├── LICENSES/                 <- REUSE license texts
├── REUSE.toml                <- Machine-readable SPDX metadata
├── README.md
├── assets/
├── docs/
├── inventory.py              <- AI-compat inventory: kind|name|locator lines (ADR-315)
├── demo.py                   <- AI-compat scripted drive: WORLD-DELTA lines (ADR-315)
├── forgebench/               <- core package: spec (Gate 0), ledger+alpha, stats (McNemar/Wilson), grading+tools, slices, backends, staged runner, qualification, leaderboard
├── tests/                    <- unittest suite incl. pipeline fixtures (fake tier, never a claim)
├── docs/USAGE.md             <- commands, slices, divisions, verdict vocabulary
├── docs/BENCHMARK_CARD.md    <- pinned public slices, licences, hashes, scoring
├── docs/P0.md                <- calibration + first real bake-off record (2026-12-11)
├── docs/METHODS.md           <- working methods: stacked solver, GRPO/RLVR recipe, eval gates, publish
├── docs/leaderboard/         <- generated static leaderboard (results/*.json)
├── results/                  <- committed real-backend result JSON (leaderboard source)
├── hf/                       <- Hugging Face Space bundle (Gradio stacked solver)
└── .aikit/                   <- this project's memory: record, ledger, decisions
```

<!-- aegean:brand-assets:start -->
## 🎨 Brand Assets

> **AI-Generated Brand Artwork.** The banner and logo are **AI-generated brand assets**. They are illustrative and may not literally depict every feature or the full project scope.
<!-- aegean:brand-assets:end -->

## 📜 License

Free for personal use under the Aegean License 1.1 (AL-1.1); see [LICENSE](LICENSE). Any commercial use needs the Aegean Commercial License 1.0 (ACL-1.0); see [COMMERCIAL.md](COMMERCIAL.md).
