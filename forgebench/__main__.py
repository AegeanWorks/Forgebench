"""ForgeBench CLI: qualify / baseline / run / bakeoff / fetch / board / ledger / train / harvest."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .backend import FakeBackend, HttpBackend
from .board import build_board
from .ledger import Ledger
from .qualify import qualify_slice
from .runner import run_baseline, run_candidate
from .search import harvest_pairs
from .training import train_lora
from .slice import fetch_slice, load_items, slice_hash
from .spec import EditSpec


def make_backend(args):
    if args.backend_kind == "fake":
        return FakeBackend(mode=args.backend_mode, model="fake-" + args.backend_mode)
    return HttpBackend(args.base_url, model=args.model)


def load_outcomes(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return data.get("outcomes", data)


def cmd_qualify(args):
    items = load_items(args.slice)
    backend = make_backend(args)
    report = qualify_slice(items, backend, load_outcomes(args.baseline))
    report["slice_hash"] = slice_hash(items)
    _emit(report, args.out)
    return 0 if report["qualified"] else 3


def _concurrency_error(concurrency, tools, repair_rounds, majority_k=1,
                       amnesiac_repair=False, entropy_branches=0):
    if concurrency < 1:
        return "concurrency must be >= 1"
    if concurrency > 1 and (tools or repair_rounds > 0 or majority_k > 1
                            or amnesiac_repair or entropy_branches > 0):
        return ("concurrency > 1 is only valid for single-shot runs "
                "(tools off, repair-rounds 0, majority_k<=1, entropy-branches 0)")
    return None


def cmd_baseline(args):
    err = _concurrency_error(args.concurrency, args.tools, args.repair_rounds)
    if err:
        print("forgebench: error: " + err, file=sys.stderr)
        return 2
    items = load_items(args.slice)
    backend = make_backend(args)
    outcomes, meta = run_baseline(
        backend, items, budget_s=args.budget_s, per_item_timeout_s=args.per_item_timeout_s,
        tools=args.tools, repair_rounds=args.repair_rounds,
        concurrency=args.concurrency)
    _emit({"outcomes": outcomes, "meta": meta, "slice_hash": slice_hash(items),
           "tier": backend.tier, "backend_model": backend.model}, args.out)
    return 0


def cmd_run(args):
    err = _concurrency_error(args.concurrency, args.tools, args.repair_rounds,
                             amnesiac_repair=args.amnesiac_repair,
                             entropy_branches=args.entropy_branches)
    if err:
        print("forgebench: error: " + err, file=sys.stderr)
        return 2
    items = load_items(args.slice)
    spec_data = json.loads(Path(args.spec).read_text(encoding="utf-8-sig"))
    spec = EditSpec.from_dict(spec_data)
    backend = make_backend(args)
    ledger = Ledger(args.ledger) if args.ledger else None
    result = run_candidate(
        spec, backend, items, load_outcomes(args.baseline), ledger,
        budget_s=args.budget_s, stage1_n=args.stage1_n, per_item_timeout_s=args.per_item_timeout_s,
        tools=args.tools, repair_rounds=args.repair_rounds,
        concurrency=args.concurrency,
        amnesiac_repair=args.amnesiac_repair,
        entropy_branches=args.entropy_branches,
        entropy_threshold=args.entropy_threshold,
        slice_meta={"slice_hash": slice_hash(items), "slice": str(args.slice)})
    _emit(result, args.out)
    return 0 if result["verdict"] != "gate0_reject" else 2


def cmd_bakeoff(args):
    items = load_items(args.slice)
    config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    baseline = load_outcomes(args.baseline)
    ledger = Ledger(args.ledger) if args.ledger else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    digest = None
    for entry in config:
        kind = entry.get("backend_kind", "fake")
        if kind == "fake":
            backend = FakeBackend(mode=entry.get("backend_mode", "oracle"),
                                  model="fake-" + entry.get("backend_mode", "oracle"))
        else:
            backend = HttpBackend(entry["base_url"], model=entry.get("model", "local"))
        spec = EditSpec.from_dict(entry.get("spec", {"name": entry["name"], "kind": "none"}))
        extra = ""
        if entry.get("exemplars_file"):
            extra = "Examples:\n" + Path(entry["exemplars_file"]).read_text(encoding="utf-8-sig")
        entry_tools = bool(entry.get("tools", False))
        entry_repairs = int(entry.get("repair_rounds", 0))
        entry_majority = int(entry.get("majority_k", 1))
        entry_amnesiac = bool(entry.get("amnesiac_repair", args.amnesiac_repair))
        entry_entropy = int(entry.get("entropy_branches", args.entropy_branches))
        entry_threshold = float(entry.get("entropy_threshold", args.entropy_threshold))
        entry_concurrency = int(entry.get("concurrency", args.concurrency))
        err = _concurrency_error(entry_concurrency, entry_tools, entry_repairs,
                                 entry_majority, entry_amnesiac, entry_entropy)
        if err:
            print("forgebench: error: " + entry["name"] + ": " + err, file=sys.stderr)
            return 2
        if digest is None:
            digest = slice_hash(items)
        result = run_candidate(
            spec, backend, items, baseline, ledger,
            budget_s=args.budget_s, stage1_n=args.stage1_n,
            per_item_timeout_s=float(entry.get("per_item_timeout_s", 20.0)),
            tools=entry_tools,
            repair_rounds=entry_repairs,
            concurrency=entry_concurrency,
            amnesiac_repair=entry_amnesiac,
            entropy_branches=entry_entropy,
            entropy_threshold=entry_threshold,
            slice_meta={"slice_hash": digest, "slice": str(args.slice),
                        "bakeoff": True},
            system_extra=extra,
            majority_k=entry_majority,
            temperature=float(entry.get("temperature", 0.8)))
        path = out_dir / (entry["name"] + ".json")
        path.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        summaries.append({"name": entry["name"], "verdict": result["verdict"],
                          "wall_ms": result["wall_ms"],
                          "delta_pp": (result.get("stats") or {}).get("delta_pp")})
    print(json.dumps(summaries, indent=1))
    return 0


def cmd_fetch(args):
    manifest = fetch_slice(args.dataset, args.split, args.count, args.out)
    print(json.dumps(manifest, indent=1, sort_keys=True))
    return 0


def cmd_board(args):
    paths = sorted(Path(args.results).glob("*.json"))
    index = build_board(paths, args.out)
    print("board: real=" + str(index["n_real"]) + " fake=" + str(index["n_fake_pipeline"]))
    return 0


def cmd_ledger(args):
    records = Ledger(args.path).records()
    verdicts = [r for r in records if r.get("phase") == "verdict"]
    print("records=" + str(len(records)) + " verdicts=" + str(len(verdicts)))
    for r in verdicts:
        print(str(r.get("candidate")) + " " + str(r.get("verdict"))
              + " wall_ms=" + str(r.get("wall_ms")))
    return 0


def cmd_train(args):
    for label, path in (("--model", args.model), ("--data", args.data)):
        if not Path(path).exists():
            print(f"error: {label} {path} not found\nWhy: training needs a local model directory and a JSONL data file.\n"
                  f"Fix: pass an existing path for {label}.", file=sys.stderr)
            return 2
    summary = train_lora(
        args.model, args.data, args.out,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        max_len=args.max_len, limit=args.limit, seed=args.seed,
        log_every=args.log_every, grad_accum=args.grad_accum,
        dtype_name=args.dtype, gradient_checkpointing=args.gradient_checkpointing,
        threads=args.threads, attn_implementation=args.attn, device=args.device,
        save_every=args.save_every, resume=args.resume,
        bucket_by_length=args.bucket_by_length, max_steps=args.max_steps,
        merge_model=args.merge_model)
    _emit(summary, None)
    return 0


def cmd_harvest(args):
    if not Path(args.slice).exists():
        print(f"error: --slice {args.slice} not found\nWhy: harvest needs a coding slice JSONL file.\n"
              "Fix: pass an existing path for --slice.", file=sys.stderr)
        return 2
    items = load_items(args.slice)
    backend = make_backend(args)
    summary = harvest_pairs(
        backend, items, args.out,
        repair_rounds=args.repair_rounds,
        amnesiac_repair=args.amnesiac_repair,
        entropy_branches=args.entropy_branches,
        entropy_threshold=args.entropy_threshold,
        budget_s=args.budget_s,
        per_item_timeout_s=args.per_item_timeout_s)
    _emit(summary, None)
    return 0


def _emit(payload, out):
    text = json.dumps(payload, indent=1, sort_keys=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n", encoding="utf-8")
    print(text)


def build_parser():
    parser = argparse.ArgumentParser(prog="forgebench", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    def backend_args(p):
        p.add_argument("--backend-kind", choices=["fake", "http"], default="fake")
        p.add_argument("--backend-mode", default="mixed",
                       help="fake mode: oracle|calc-oracle|code-oracle|mixed|wrong|empty")
        p.add_argument("--base-url", default="http://127.0.0.1:8280/v1")
        p.add_argument("--model", default="local-model")

    def run_args(p):
        p.add_argument("--tools", action="store_true")
        p.add_argument("--repair-rounds", type=int, default=0)
        p.add_argument("--amnesiac-repair", action="store_true",
                       help="drop prior broken code on repair round >= 2 (frame break)")
        p.add_argument("--entropy-branches", type=int, default=0,
                       help="fork up to N top-logprob branches at peak entropy on code failure")
        p.add_argument("--entropy-threshold", type=float, default=0.8,
                       help="minimum Shannon entropy to trigger tree branching")
        p.add_argument("--concurrency", type=int, default=1,
                       help="parallel single-shot requests (default 1 = sequential)")

    p = sub.add_parser("qualify"); backend_args(p)
    p.add_argument("--slice", required=True); p.add_argument("--baseline")
    p.add_argument("--out"); p.set_defaults(fn=cmd_qualify)

    p = sub.add_parser("baseline"); backend_args(p); run_args(p)
    p.add_argument("--slice", required=True); p.add_argument("--out", required=True)
    p.add_argument("--budget-s", type=float, default=600.0)
    p.add_argument("--per-item-timeout-s", type=float, default=30.0); p.set_defaults(fn=cmd_baseline)

    p = sub.add_parser("run"); backend_args(p); run_args(p)
    p.add_argument("--slice", required=True); p.add_argument("--spec", required=True)
    p.add_argument("--baseline"); p.add_argument("--ledger"); p.add_argument("--out")
    p.add_argument("--budget-s", type=float, default=55.0)
    p.add_argument("--per-item-timeout-s", type=float, default=20.0)
    p.add_argument("--stage1-n", type=int, default=30); p.set_defaults(fn=cmd_run)

    p = sub.add_parser("bakeoff"); run_args(p)
    p.add_argument("--slice", required=True); p.add_argument("--config", required=True)
    p.add_argument("--baseline"); p.add_argument("--ledger")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--budget-s", type=float, default=55.0)
    p.add_argument("--stage1-n", type=int, default=30); p.set_defaults(fn=cmd_bakeoff)

    p = sub.add_parser("fetch")
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="train"); p.add_argument("--count", type=int, default=100)
    p.add_argument("--out", required=True); p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("board")
    p.add_argument("--results", default="results"); p.add_argument("--out", default="site")
    p.set_defaults(fn=cmd_board)

    p = sub.add_parser("ledger")
    p.add_argument("--path", required=True); p.set_defaults(fn=cmd_ledger)

    p = sub.add_parser("train")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=320)
    p.add_argument("--limit", type=int, default=0,
                   help="examples to use; 0 = all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--gradient-checkpointing",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--device", choices=["cpu", "dml", "cuda"], default="cpu",
                   help="dml is experimental and slower for this model")
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--bucket-by-length",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-steps", type=int, default=0,
                   help="stop after N optimizer steps; 0 = full epochs")
    p.add_argument("--merge-model",
                   action=argparse.BooleanOptionalAction, default=True,
                   help="write the merged fp32 copy; skip with --no-merge-model")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("harvest"); backend_args(p)
    p.add_argument("--slice", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repair-rounds", type=int, default=2)
    p.add_argument("--amnesiac-repair", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--entropy-branches", type=int, default=0)
    p.add_argument("--entropy-threshold", type=float, default=0.8)
    p.add_argument("--budget-s", type=float, default=600.0)
    p.add_argument("--per-item-timeout-s", type=float, default=30.0)
    p.set_defaults(fn=cmd_harvest)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
