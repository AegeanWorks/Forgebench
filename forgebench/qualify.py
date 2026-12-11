"""Instrument qualification (Gate 1): audits + determinism repeat check."""
import time

from .runner import grade_item
from .slice import distinctness, headroom_audit


def qualify_slice(items, backend, baseline_outcomes=None, repeat_n=10):
    distinct = distinctness(items)
    distinct_ok = distinct["repeat_fraction"] < 0.5
    headroom = None
    headroom_ok = True
    if baseline_outcomes:
        headroom = headroom_audit(items, baseline_outcomes)
        headline = [v for v in headroom.values() if not v["diagnostic_only"]]
        headroom_ok = bool(headline)
    deadline = time.monotonic() + 600.0
    sample = items[:repeat_n]
    flips = 0
    for item in sample:
        first = grade_item(backend, item, False, 0, deadline, 30.0)
        second = grade_item(backend, item, False, 0, deadline, 30.0)
        if first["passed"] != second["passed"]:
            flips += 1
    return {
        "distinctness": distinct,
        "distinctness_ok": distinct_ok,
        "headroom": headroom,
        "headroom_ok": headroom_ok,
        "determinism": {"repeat_n": len(sample), "flips": flips,
                        "ok": flips == 0},
        "qualified": bool(distinct_ok and headroom_ok and flips == 0),
        "tier": getattr(backend, "tier", "?"),
    }