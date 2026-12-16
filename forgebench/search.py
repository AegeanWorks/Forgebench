"""Entropy-triggered tree search, amnesiac repair prompts, and STaR/DPO harvesting."""
import json
import math
import os
import time
from pathlib import Path

from .backend import BackendError
from .grade import grade_code

AMNESIAC_SHIFT = (
    "Do NOT repeat the previous approach. Write a completely different, simpler "
    "algorithm using Python built-ins/stdlib or a different data structure."
)


def token_entropies(logprobs):
    """Shannon entropy per generated token from OpenAI-style logprobs['content']."""
    rows = (logprobs or {}).get("content") or []
    result = []
    for row in rows:
        choices = row.get("top_logprobs") or []
        vals = [float(c["logprob"]) for c in choices if c.get("logprob") is not None]
        if not vals and row.get("logprob") is not None:
            vals = [float(row["logprob"])]
        probs = [math.exp(v) for v in vals]
        total = sum(probs)
        if total <= 0.0:
            result.append(0.0)
        else:
            result.append(-sum((p / total) * math.log(p / total) for p in probs))
    return result


def choose_split(entropies, threshold=0.8):
    """Return highest-entropy token index meeting threshold, or None."""
    if not entropies:
        return None
    idx = max(range(len(entropies)), key=entropies.__getitem__)
    return idx if entropies[idx] >= threshold else None


def branch_alternatives(token_rows, split_index, max_branches=4):
    """Return (prefix_before_split, [alternative_tokens]) at split_index."""
    if split_index < 0 or split_index >= len(token_rows):
        raise IndexError("split_index outside token_rows")
    prefix = "".join(str(row.get("token", "")) for row in token_rows[:split_index])
    row = token_rows[split_index]
    chosen = row.get("token", "")
    alts = []
    for alt in row.get("top_logprobs") or []:
        tok = alt.get("token", "")
        if tok and tok != chosen and tok not in alts:
            alts.append(tok)
        if len(alts) >= max_branches:
            break
    return prefix, alts


def build_amnesiac_messages(item, err, system_extra=""):
    """Clean-context repair prompt: drops prior broken code, keeps only problem + runtime err."""
    system = (
        "Write the Python solution. Reply with a short plan, then "
        "the code in one python fenced block, nothing after it."
    )
    if system_extra:
        system = system + "\n\n" + system_extra
    prompt = item.get("prompt", "")
    context = item.get("context", "")
    if context:
        prompt = "Context:\n" + context + "\n\n" + prompt
    user = (
        prompt
        + "\n\nA previous attempt failed with:\n"
        + str(err or "test failure")
        + "\n\n"
        + AMNESIAC_SHIFT
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def entropy_tree_ask(backend, item, messages, deadline, per_item_timeout_s,
                     max_branches=4, threshold=0.8):
    """Pass-1 with logprobs; on code failure, fork top-k alternatives at peak entropy."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("watchdog")
    timeout_s = min(per_item_timeout_s, max(1.0, remaining))
    text, logprobs = backend.chat_with_logprobs(
        messages, timeout_s=timeout_s, item=item, temperature=0.0, top_logprobs=5)
    if item.get("kind") != "code":
        return text, 0
    passed, _err = grade_code(item, text)
    if passed:
        return text, 0
    token_rows = (logprobs or {}).get("content") or []
    split_idx = choose_split(token_entropies(logprobs), threshold=threshold)
    if split_idx is None:
        return text, 0
    prefix, alts = branch_alternatives(token_rows, split_idx, max_branches=max_branches)
    user_prompt = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    branches_tried = 0
    for forced in alts:
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        b_timeout = min(per_item_timeout_s, max(1.0, rem))
        branches_tried += 1
        suffix = backend.complete(
            user_prompt + "\n\n" + prefix + forced,
            timeout_s=b_timeout, item=item, temperature=0.0)
        candidate = prefix + forced + suffix
        b_passed, _b_err = grade_code(item, candidate)
        if b_passed:
            return candidate, branches_tried
    return text, branches_tried


def harvest_pairs(backend, items, out_path, *, repair_rounds=2, amnesiac_repair=True,
                  entropy_branches=0, entropy_threshold=0.8,
                  budget_s=600.0, per_item_timeout_s=30.0):
    """Harvest (prompt, rejected, chosen) preference pairs from search/repair rescues."""
    started = time.monotonic()
    deadline = started + budget_s
    pairs = []
    pass1_count = 0
    probe_errors = 0
    for item in items:
        if item.get("kind") != "code":
            continue
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        system = (
            "Write the Python solution. Reply with a short plan, then "
            "the code in one python fenced block, nothing after it."
        )
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": item.get("prompt", "")}]
        try:
            t_out = min(per_item_timeout_s, max(1.0, rem))
            if entropy_branches > 0:
                first_text, logprobs = backend.chat_with_logprobs(
                    messages, timeout_s=t_out, item=item, temperature=0.0, top_logprobs=5)
            else:
                first_text = backend.chat(messages, timeout_s=t_out, item=item, temperature=0.0)
                logprobs = {}
        except BackendError:
            probe_errors += 1
            continue
        passed, err = grade_code(item, first_text)
        if passed:
            pass1_count += 1
            continue
        chosen = None
        method = None
        if entropy_branches > 0 and logprobs:
            token_rows = logprobs.get("content") or []
            split_idx = choose_split(token_entropies(logprobs), threshold=entropy_threshold)
            if split_idx is not None:
                prefix, alts = branch_alternatives(token_rows, split_idx, max_branches=entropy_branches)
                for forced in alts:
                    r2 = deadline - time.monotonic()
                    if r2 <= 0:
                        break
                    try:
                        suffix = backend.complete(
                            item.get("prompt", "") + "\n\n" + prefix + forced,
                            timeout_s=min(per_item_timeout_s, max(1.0, r2)),
                            item=item, temperature=0.0)
                    except BackendError:
                        probe_errors += 1
                        continue
                    cand = prefix + forced + suffix
                    if grade_code(item, cand)[0]:
                        chosen = cand
                        method = "entropy-tree"
                        break
        if chosen is None and repair_rounds > 0:
            cur_msgs = list(messages)
            cur_text, cur_err = first_text, err
            for r_idx in range(1, repair_rounds + 1):
                r_rem = deadline - time.monotonic()
                if r_rem <= 0:
                    break
                if amnesiac_repair and r_idx >= 2:
                    cur_msgs = build_amnesiac_messages(item, cur_err)
                else:
                    cur_msgs = cur_msgs + [
                        {"role": "assistant", "content": cur_text},
                        {"role": "user", "content": "Tests failed: " + cur_err + "\nFix the code and reply again."},
                    ]
                try:
                    cur_text = backend.chat(
                        cur_msgs, timeout_s=min(per_item_timeout_s, max(1.0, r_rem)),
                        item=item, temperature=0.0)
                except BackendError:
                    probe_errors += 1
                    break
                ok, cur_err = grade_code(item, cur_text)
                if ok:
                    chosen = cur_text
                    method = "amnesiac-repair" if (amnesiac_repair and r_idx >= 2) else "repair"
                    break
        if chosen is not None:
            pairs.append({
                "id": item.get("id", ""),
                "prompt": item.get("prompt", ""),
                "rejected": first_text,
                "chosen": chosen,
                "method": method,
            })
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in pairs:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)
    return {
        "n_code_items": sum(1 for it in items if it.get("kind") == "code"),
        "pass1_passed": pass1_count,
        "harvested": len(pairs),
        "probe_errors": probe_errors,
        "out": str(out),
        "wall_ms": round((time.monotonic() - started) * 1000.0, 1),
    }
