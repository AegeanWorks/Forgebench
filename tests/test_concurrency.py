"""Concurrency: single-shot parallel runs must match the sequential path."""
import tempfile
import time
import unittest
from pathlib import Path

from forgebench.__main__ import main
from forgebench.backend import FakeBackend
from forgebench.runner import DeadlineExceeded, run_baseline, run_candidate
from forgebench.slice import load_items
from forgebench.spec import EditSpec

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "dev-fixture.jsonl"


def spec(name="cand"):
    return EditSpec.from_dict({"name": name, "kind": "none", "model_id": "t"})


class SlowBackend(FakeBackend):
    def chat(self, messages, max_tokens=256, timeout_s=30, item=None, temperature=0.0):
        time.sleep(0.05)
        return super().chat(messages, max_tokens, timeout_s, item, temperature)


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.items = load_items(FIXTURE)

    def test_baseline_outcomes_match(self):
        seq, _ = run_baseline(FakeBackend("mixed"), self.items, concurrency=1)
        par, meta = run_baseline(FakeBackend("mixed"), self.items, concurrency=4)
        self.assertEqual(seq, par)
        self.assertEqual(meta["probe_errors"], 0)

    def test_candidate_outcomes_match(self):
        baseline, _ = run_baseline(FakeBackend("wrong"), self.items, concurrency=1)
        seq = run_candidate(spec("seq"), FakeBackend("mixed"), self.items,
                            baseline, None, stage1_n=99, concurrency=1)
        par = run_candidate(spec("par"), FakeBackend("mixed"), self.items,
                            baseline, None, stage1_n=99, concurrency=4)
        self.assertEqual(seq["outcomes"], par["outcomes"])
        self.assertEqual([r["id"] for r in seq["rows"]],
                         [r["id"] for r in par["rows"]])
        self.assertEqual(seq["verdict"], par["verdict"])
        self.assertEqual(par["items_done"], len(self.items))

    def test_stage1_kill_across_chunks(self):
        baseline, _ = run_baseline(FakeBackend("oracle"), self.items, concurrency=1)
        result = run_candidate(spec("bad"), FakeBackend("wrong"), self.items,
                               baseline, None, stage1_n=7, concurrency=4)
        self.assertEqual(result["verdict"], "SCREEN_INCOMPLETE")
        self.assertEqual(result["items_done"], 8)

    def test_baseline_deadline_raises_in_both_paths(self):
        with self.assertRaises(DeadlineExceeded):
            run_baseline(SlowBackend("mixed"), self.items, budget_s=0.08, concurrency=1)
        with self.assertRaises(DeadlineExceeded):
            run_baseline(SlowBackend("mixed"), self.items, budget_s=0.08, concurrency=4)

    def test_invalid_combinations_raise(self):
        with self.assertRaises(ValueError):
            run_candidate(spec(), FakeBackend("mixed"), self.items, None, None,
                          tools=True, concurrency=4)
        with self.assertRaises(ValueError):
            run_candidate(spec(), FakeBackend("mixed"), self.items, None, None,
                          repair_rounds=1, concurrency=4)
        with self.assertRaises(ValueError):
            run_candidate(spec(), FakeBackend("mixed"), self.items, None, None,
                          majority_k=3, concurrency=4)
        with self.assertRaises(ValueError):
            run_baseline(FakeBackend("mixed"), self.items, tools=True, concurrency=4)

    def test_cli_rejects_invalid_concurrency(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "b.json"
            code = main(["baseline", "--slice", str(FIXTURE), "--out", str(out),
                         "--tools", "--concurrency", "4"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
