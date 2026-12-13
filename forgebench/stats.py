"""Paired statistics: exact McNemar and Wilson intervals (stdlib only)."""
import math


def mcnemar_exact(gains, losses):
    """Two-sided exact McNemar p-value from discordant pair counts."""
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    # Build each exact binomial coefficient from the previous one, avoiding
    # a fresh combinatorial calculation for every term of the tail.
    coefficient = 1
    tail_count = 0
    for i in range(k + 1):
        tail_count += coefficient
        coefficient = coefficient * (n - i) // (i + 1)
    tail = tail_count * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def wilson_interval(passed, total, z=1.96):
    """95% Wilson score interval for a pass rate."""
    if total <= 0:
        return (0.0, 1.0)
    p = passed / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = (z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def compare_outcomes(baseline, candidate):
    """Paired comparison of {item_id: passed} dicts. Returns a stats dict."""
    common = sorted(set(baseline) & set(candidate))
    gains = sum(1 for i in common if candidate[i] and not baseline[i])
    losses = sum(1 for i in common if baseline[i] and not candidate[i])
    b_pass = sum(1 for i in common if baseline[i])
    c_pass = sum(1 for i in common if candidate[i])
    n = len(common)
    return {
        "n_paired": n,
        "baseline_passed": b_pass,
        "candidate_passed": c_pass,
        "gains": gains,
        "losses": losses,
        "delta_pp": round(100.0 * (c_pass - b_pass) / n, 3) if n else 0.0,
        "mcnemar_p": mcnemar_exact(gains, losses),
        "baseline_wilson95": [round(v, 4) for v in wilson_interval(b_pass, n)],
        "candidate_wilson95": [round(v, 4) for v in wilson_interval(c_pass, n)],
    }
