"""Staged runner: Gate 0 -> stage-1 screen -> full dev -> verdict. 60 s cap."""
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

from .backend import BackendError, calc_reply
from .grade import extract_final, grade_code, grade_reasoning, last_number
from .search import build_amnesiac_messages, entropy_tree_ask
from .spec import SpecError, validate_gate0
from .stats import compare_outcomes

SYSTEM_MATH = ("Solve step by step, then end with a line 'FINAL: <answer>' "
               "containing only the final answer.")
SYSTEM_CODE = ("Write the Python solution. Reply with a short plan, then "
               "the code in one python fenced block, nothing after it.")


class DeadlineExceeded(RuntimeError):
    pass


def build_messages(item, tools, system_extra=""):
    context = item.get("context", "")
    prompt = item.get("prompt", "")
    if context:
        prompt = "Context:\n" + context + "\n\n" + prompt
    system = SYSTEM_CODE if item.get("kind") == "code" else SYSTEM_MATH
    if system_extra:
        system = system + "\n\n" + system_extra
    if tools:
        system += (" You may ask for a calculation with a line 'CALC: <expr>' "
                   "and you will receive 'CALC_RESULT: <value>'.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": prompt}]


def ask_item(backend, item, tools, repair_rounds, deadline, per_item_timeout_s,
             system_extra="", temperature=0.0, amnesiac_repair=False):
    """One item, optional CALC tool rounds and code repair rounds."""
    messages = build_messages(item, tools, system_extra)
    tool_calls = 0
    repairs = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DeadlineExceeded("watchdog")
        timeout_s = min(per_item_timeout_s, max(1.0, remaining))
        text = backend.chat(messages, timeout_s=timeout_s, item=item, temperature=temperature)
        if tools:
            reply = calc_reply(text)
            if reply is not None and tool_calls < 2:
                tool_calls += 1
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content": reply})
                continue
        if item.get("kind") == "code" and repairs < repair_rounds:
            passed, err = grade_code(item, text)
            if not passed:
                repairs += 1
                if amnesiac_repair and repairs >= 2:
                    messages = build_amnesiac_messages(item, err, system_extra)
                else:
                    messages.append({"role": "assistant", "content": text})
                    messages.append({"role": "user",
                                     "content": "Tests failed: " + err
                                     + "\nFix the code and reply again."})
                continue
        return text, tool_calls, repairs


def grade_item(backend, item, tools, repair_rounds, deadline, per_item_timeout_s, system_extra="",
               majority_k=1, temperature=0.8, amnesiac_repair=False,
               entropy_branches=0, entropy_threshold=0.8):
    started = time.monotonic()
    tool_calls, repairs, samples, branches = 0, 0, 1, 0
    try:
        if majority_k and majority_k > 1:
            text, samples = _majority_ask(
                backend, item, deadline, per_item_timeout_s, system_extra,
                majority_k, temperature)
        elif entropy_branches and entropy_branches > 0 and item.get("kind") == "code":
            messages = build_messages(item, tools, system_extra)
            try:
                text, branches = entropy_tree_ask(
                    backend, item, messages, deadline, per_item_timeout_s,
                    max_branches=entropy_branches, threshold=entropy_threshold)
            except TimeoutError as exc:
                raise DeadlineExceeded(str(exc)) from exc
            if repair_rounds > 0:
                ok_e, err_e = grade_code(item, text)
                if not ok_e:
                    for _ in range(repair_rounds):
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise DeadlineExceeded("watchdog")
                        repairs += 1
                        if amnesiac_repair:
                            r_msgs = build_amnesiac_messages(item, err_e, system_extra)
                        else:
                            r_msgs = messages + [
                                {"role": "assistant", "content": text},
                                {"role": "user", "content": "Tests failed: " + err_e + "\nFix the code and reply again."},
                            ]
                        text = backend.chat(
                            r_msgs, timeout_s=min(per_item_timeout_s, max(1.0, rem)),
                            item=item, temperature=0.0)
                        ok_e, err_e = grade_code(item, text)
                        if ok_e:
                            break
        else:
            text, tool_calls, repairs = ask_item(
                backend, item, tools, repair_rounds, deadline, per_item_timeout_s,
                system_extra, amnesiac_repair=amnesiac_repair)
    except BackendError as exc:
        # Per-item probe isolation: a timed-out/crashed generation scores
        # as a failed probe for this item only and is reported, instead of
        # aborting a long run and losing every completed item.
        ms = round((time.monotonic() - started) * 1000.0, 1)
        return {"id": item["id"], "passed": False, "family": item.get("family", "?"),
                "ms": ms, "tool_calls": tool_calls, "repairs": repairs,
                "samples": samples, "branches": branches, "error": str(exc)[:200]}
    if item.get("kind") == "code":
        passed, _err = grade_code(item, text)
    else:
        passed = grade_reasoning(item, text)
    ms = round((time.monotonic() - started) * 1000.0, 1)
    return {"id": item["id"], "passed": bool(passed), "family": item.get("family", "?"),
            "ms": ms, "tool_calls": tool_calls, "repairs": repairs,
            "samples": samples, "branches": branches}


def _majority_ask(backend, item, deadline, per_item_timeout_s, system_extra, majority_k, temperature):
    """Self-consistency: sample until one answer clinches a majority."""
    texts = []
    counts = {}
    order = []
    for _round in range(majority_k):
        text, _tc, _rep = ask_item(
            backend, item, False, 0, deadline, per_item_timeout_s,
            system_extra, temperature=temperature)
        ans = extract_final(text) or last_number(text)
        texts.append((ans, text))
        if ans is not None:
            if ans not in counts:
                order.append(ans)
            counts[ans] = counts.get(ans, 0) + 1
            if counts[ans] > majority_k // 2:
                break
    if not counts:
        return texts[0][1], len(texts)
    best = max(order, key=lambda a: counts[a])
    for ans, text in texts:
        if ans == best:
            return text, len(texts)
    return texts[0][1], len(texts)


def _chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def screen_order(items):
    """Deterministic family-interleaved order for a stratified stage 1."""
    by_family = defaultdict(deque)
    for item in items:
        by_family[item.get("family", "?")].append(item)
    ordered = []
    active = [by_family[fam] for fam in sorted(by_family)]
    while active:
        remaining = []
        for family in active:
            ordered.append(family.popleft())
            if family:
                remaining.append(family)
        active = remaining
    return ordered


def run_candidate(spec, backend, items, baseline_outcomes, ledger, *,
                  budget_s=55.0, stage1_n=30, per_item_timeout_s=20.0,
                  tools=False, repair_rounds=0, slice_meta=None, system_extra="",
                  majority_k=1, temperature=0.8, concurrency=1,
                  amnesiac_repair=False, entropy_branches=0, entropy_threshold=0.8):
    """Run one candidate end to end. Returns the result dict (also ledgered)."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if concurrency > 1 and (tools or repair_rounds > 0 or (majority_k and majority_k > 1)
                            or amnesiac_repair or entropy_branches > 0):
        raise ValueError("concurrency > 1 is only valid for single-shot runs "
                         "(tools off, repair_rounds=0, majority_k<=1, entropy_branches=0)")
    started = time.monotonic()
    deadline = started + budget_s
    slice_meta = slice_meta or {}
    base_record = {"candidate": spec.name, "spec_hash": spec.spec_hash(),
                   "class_key": spec.class_key(), "kind": spec.kind,
                   "slice_hash": slice_meta.get("slice_hash", ""),
                   "division": ("sampled-majority" if majority_k and majority_k > 1
                                else "tool-assisted" if (tools or repair_rounds or amnesiac_repair or entropy_branches > 0)
                                else "single-shot")}
    try:
        validate_gate0(spec)
    except SpecError as exc:
        result = dict(base_record, verdict="gate0_reject", reason=str(exc),
                      wall_ms=round((time.monotonic() - started) * 1000.0, 1),
                      verification_tier=getattr(backend, "tier", "?"))
        if ledger is not None:
            ledger.append(dict(result, phase="verdict"))
        return result
    if ledger is not None:
        ledger.append(dict(base_record, phase="start"))
    ordered = screen_order(items)
    alpha = ledger.alpha_for(spec.class_key()) if ledger is not None else 0.05
    outcomes = {}
    rows = []
    verdict = "complete"
    reason = ""
    try:
        if concurrency <= 1:
            for idx, item in enumerate(ordered):
                row = grade_item(backend, item, tools, repair_rounds,
                                 deadline, per_item_timeout_s, system_extra,
                                 majority_k=majority_k, temperature=temperature,
                                 amnesiac_repair=amnesiac_repair,
                                 entropy_branches=entropy_branches,
                                 entropy_threshold=entropy_threshold)
                outcomes[item["id"]] = row["passed"]
                rows.append(row)
                if idx + 1 == stage1_n and baseline_outcomes:
                    if _stage1_kill(rows, baseline_outcomes):
                        verdict = "SCREEN_INCOMPLETE"
                        reason = "stage-1 floor kill (resolvable family loss)"
                        break
        else:
            stage1_checked = False
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                for chunk in _chunks(ordered, concurrency):
                    futures = [
                        pool.submit(grade_item, backend, item, tools, repair_rounds,
                                    deadline, per_item_timeout_s, system_extra,
                                    majority_k=majority_k, temperature=temperature)
                        for item in chunk]
                    deadline_exc = None
                    for item, future in zip(chunk, futures):
                        try:
                            row = future.result()
                        except DeadlineExceeded as exc:
                            deadline_exc = exc
                            continue
                        outcomes[item["id"]] = row["passed"]
                        rows.append(row)
                    if deadline_exc is not None:
                        verdict = "SCREEN_INCOMPLETE"
                        reason = type(deadline_exc).__name__ + ": " + str(deadline_exc)
                        break
                    if (not stage1_checked and baseline_outcomes
                            and len(rows) >= stage1_n):
                        stage1_checked = True
                        if _stage1_kill(rows[:stage1_n], baseline_outcomes):
                            verdict = "SCREEN_INCOMPLETE"
                            reason = "stage-1 floor kill (resolvable family loss)"
                            break
    except DeadlineExceeded as exc:
        verdict = "SCREEN_INCOMPLETE"
        reason = type(exc).__name__ + ": " + str(exc)
    stats = compare_outcomes(baseline_outcomes, outcomes) if baseline_outcomes else None
    if verdict == "complete" and stats is not None:
        if stats["delta_pp"] < 0 and stats["mcnemar_p"] < alpha:
            verdict = "reject"
        elif stats["delta_pp"] > 0 and stats["mcnemar_p"] < alpha:
            verdict = "gain_candidate"
        elif stats["delta_pp"] == 0:
            verdict = "no_gain"
        else:
            verdict = "no_gain"
    wall_ms = round((time.monotonic() - started) * 1000.0, 1)
    result = dict(base_record, schema=1, verdict=verdict, reason=reason,
                  spec=spec.to_dict(), alpha=alpha, stats=stats,
                  items_done=len(rows), items_total=len(items),
                  median_item_ms=_median([r["ms"] for r in rows]),
                  wall_ms=wall_ms, budget_s=budget_s, majority_k=majority_k,
                  verification_tier=getattr(backend, "tier", "?"),
                  backend_model=getattr(backend, "model", ""),
                  deterministic=bool(getattr(backend, "deterministic", False)),
                  probe_errors=sum(1 for r in rows if r.get("error")),
                  outcomes=outcomes, rows=rows, slice_meta=slice_meta)
    if ledger is not None:
        slim = {k: v for k, v in result.items() if k not in ("outcomes", "rows", "spec")}
        ledger.append(dict(slim, phase="verdict"))
    return result


def _stage1_kill(rows, baseline):
    """Resolvable-loss floor: >=3 net losses in one family (ADR-126 spirit)."""
    by_family = {}
    for row in rows:
        slot = by_family.setdefault(row["family"], [0, 0, 0])
        base = baseline.get(row["id"])
        if base is None:
            continue
        slot[2] += 1
        if row["passed"] and not base:
            slot[0] += 1
        elif base and not row["passed"]:
            slot[1] += 1
    return any(losses >= 3 and losses >= gains + 3 for gains, losses, _n in by_family.values())


def _median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[mid], 1)
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 1)


def run_baseline(backend, items, *, budget_s=600.0, per_item_timeout_s=30.0,
                 tools=False, repair_rounds=0, concurrency=1):
    """Probe the parent on a slice; returns (outcomes, meta). Baseline runs
    are one-time qualification work, outside the per-candidate 60 s clock."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if concurrency > 1 and (tools or repair_rounds > 0):
        raise ValueError("concurrency > 1 is only valid for single-shot runs "
                         "(tools off, repair_rounds=0)")
    started = time.monotonic()
    deadline = started + budget_s
    outcomes = {}
    rows = []
    ordered = screen_order(items)
    if concurrency <= 1:
        for item in ordered:
            row = grade_item(backend, item, tools, repair_rounds,
                             deadline, per_item_timeout_s)
            outcomes[item["id"]] = row["passed"]
            rows.append(row)
    else:
        deadline_exc = None
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for chunk in _chunks(ordered, concurrency):
                futures = [
                    pool.submit(grade_item, backend, item, tools, repair_rounds,
                                deadline, per_item_timeout_s)
                    for item in chunk]
                for item, future in zip(chunk, futures):
                    try:
                        row = future.result()
                    except DeadlineExceeded as exc:
                        deadline_exc = exc
                        break
                    outcomes[item["id"]] = row["passed"]
                    rows.append(row)
                if deadline_exc is not None:
                    break
        if deadline_exc is not None:
            raise deadline_exc
    errors = [r["id"] for r in rows if r.get("error")]
    elapsed_s = round(time.monotonic() - started, 3)
    meta = {"elapsed_s": elapsed_s,
            "median_item_ms": _median([r["ms"] for r in rows]),
            "items_per_s": round(len(rows) / max(0.001, elapsed_s), 4),
            "probe_errors": len(errors), "probe_error_ids": errors[:50]}
    return outcomes, meta
