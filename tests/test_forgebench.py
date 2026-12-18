"""ForgeBench v1 tests: pipeline, gates, stats, grading, tools, board."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from forgebench.backend import FakeBackend
from forgebench.board import build_board
from forgebench.grade import grade_code, grade_reasoning, safe_calc
from forgebench.ledger import Ledger
from forgebench.runner import run_baseline, run_candidate, screen_order
from forgebench.slice import distinctness, load_items, slice_hash
from forgebench.spec import EditSpec, SpecError, validate_gate0
from forgebench.stats import compare_outcomes, mcnemar_exact

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "dev-fixture.jsonl"


def spec(**kw):
    base = {"name": "cand", "kind": "none", "model_id": "test-model"}
    base.update(kw)
    return EditSpec.from_dict(base)


class StatsTests(unittest.TestCase):
    def test_mcnemar_known(self):
        self.assertAlmostEqual(mcnemar_exact(9, 2), 0.0654, places=3)
        self.assertEqual(mcnemar_exact(0, 0), 1.0)

    def test_compare(self):
        stats = compare_outcomes({"a": True, "b": False, "c": True},
                                 {"a": True, "b": True, "c": False})
        self.assertEqual(stats["gains"], 1)
        self.assertEqual(stats["losses"], 1)
        self.assertEqual(stats["n_paired"], 3)

    def test_mcnemar_matches_exact_binomial_sum(self):
        for n in list(range(101)) + [500, 1000]:
            for gains in {0, n // 4, n // 2, n}:
                losses = n - gains
                tail = sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) * (0.5 ** n)
                expected = min(1.0, 2.0 * tail)
                self.assertEqual(mcnemar_exact(gains, losses), expected)


class Gate0Tests(unittest.TestCase):
    def test_q8_dose_power_of_two(self):
        bad = spec(kind="gguf-patch", tensor="blk.0.ffn_down.weight",
                   channel="down_proj", rows=[1, 2], dose=0.3)
        with self.assertRaises(SpecError):
            validate_gate0(bad)

    def test_channel_mismatch(self):
        bad = spec(kind="gguf-patch", tensor="blk.0.ffn_up.weight",
                   channel="down_proj", rows=[1], dose=0.5)
        with self.assertRaises(SpecError):
            validate_gate0(bad)

    def test_closed_class_refused(self):
        bad = spec(kind="gguf-patch", model_id="SmolLM2-135M",
                   tensor="blk.0.ffn_down.weight", channel="down_proj",
                   rows=[80], dose=0.0,
                   meta={"granularity": "single-neuron"})
        with self.assertRaises(SpecError):
            validate_gate0(bad)

    def test_closed_class_with_hypothesis_ok(self):
        ok = spec(kind="gguf-patch", model_id="SmolLM2-135M",
                  tensor="blk.0.ffn_down.weight", channel="down_proj",
                  rows=[80], dose=0.0, allow_closed="new profile hypothesis",
                  meta={"granularity": "single-neuron"})
        self.assertIs(validate_gate0(ok), ok)


class GradeTests(unittest.TestCase):
    def test_reasoning_trace_required(self):
        item = {"answer": "42"}
        self.assertFalse(grade_reasoning(item, "FINAL: 42"))
        self.assertTrue(grade_reasoning(item, "step one\nstep two\nFINAL: 42"))
        self.assertFalse(grade_reasoning(item, "step one\nstep two\nFINAL: 41"))
        self.assertTrue(grade_reasoning(item, "saved 30 and 12 more\naltogether 42 clips"))

    def test_safe_calc(self):
        self.assertEqual(safe_calc("12+30"), 42)
        with self.assertRaises(ValueError):
            safe_calc("__import__('os')")

    def test_code_exec(self):
        item = {"tests": ["assert add(2, 3) == 5"]}
        ok, _ = grade_code(item, "```python\ndef add(a, b):\n    return a + b\n```")
        self.assertTrue(ok)
        bad, _ = grade_code(item, "```python\ndef add(a, b):\n    return a - b\n```")
        self.assertFalse(bad)

    def test_humaneval_check_invoked(self):
        item = {"family": "humaneval", "entry_point": "add",
                "prompt": "def add(a, b):\n    pass\n",
                "tests": ["def check(candidate):\n    assert candidate(2, 3) == 5\n"]}
        ok, _ = grade_code(item, "```python\ndef add(a, b):\n    return a + b\n```")
        self.assertTrue(ok)
        bad, _ = grade_code(item, "```python\ndef add(a, b):\n    return a - b\n```")
        self.assertFalse(bad)
        prompt_only = {"family": "humaneval", "prompt": "def add(a, b):\n    pass\n",
                       "tests": ["def check(candidate):\n    assert candidate(2, 3) == 5\n"]}
        ok2, _ = grade_code(prompt_only, "```python\ndef add(a, b):\n    return a + b\n```")
        self.assertTrue(ok2)


class LedgerTests(unittest.TestCase):
    def test_alpha_budget(self):
        with tempfile.TemporaryDirectory() as td:
            led = Ledger(Path(td) / "l.jsonl")
            self.assertEqual(led.alpha_for("m:none"), 0.05)
            led.append({"phase": "verdict", "class_key": "m:none", "verdict": "no_gain"})
            self.assertAlmostEqual(led.alpha_for("m:none"), 0.05)


class SliceTests(unittest.TestCase):
    def test_fixture_hash_and_distinct(self):
        items = load_items(FIXTURE)
        self.assertEqual(len(items), 10)
        self.assertEqual(len(slice_hash(items)), 16)
        self.assertEqual(distinctness(items)["unique_prompts"], 10)

    def test_distinctness_repeated_missing_and_empty_prompts(self):
        items = [{"prompt": "a"}, {"prompt": "a"}, {"prompt": "b"}, {}]
        self.assertEqual(distinctness(items),
                         {"n": 4, "unique_prompts": 3, "repeat_fraction": 0.25})
        self.assertEqual(distinctness([]),
                         {"n": 0, "unique_prompts": 0, "repeat_fraction": 1.0})


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.items = load_items(FIXTURE)

    def test_screen_order_interleaves_sorted_families_until_exhausted(self):
        items = [{"id": "b1", "family": "b"}, {"id": "a1", "family": "a"},
                 {"id": "b2", "family": "b"}, {"id": "default"},
                 {"id": "b3", "family": "b"}, {"id": "a2", "family": "a"},
                 {"id": "b4", "family": "b"}]
        original = list(items)
        self.assertEqual([item["id"] for item in screen_order(items)],
                         ["default", "a1", "b1", "a2", "b2", "b3", "b4"])
        self.assertEqual(items, original)
        self.assertEqual(screen_order([]), [])

    def test_screen_order_preserves_stage1_floor_and_ledger(self):
        items = [{"id": family + str(i), "family": family, "kind": "math", "answer": "1"}
                 for family, i in [("b", 1), ("a", 1), ("b", 2), ("a", 2),
                                   ("b", 3), ("a", 3), ("b", 4)]]
        baseline = {item["id"]: True for item in items}
        with tempfile.TemporaryDirectory() as td:
            ledger = Ledger(Path(td) / "ledger.jsonl")
            result = run_candidate(spec(), FakeBackend("wrong"), items, baseline,
                                   ledger, stage1_n=5)
            records = ledger.records()
        self.assertEqual([row["id"] for row in result["rows"]],
                         ["a1", "b1", "a2", "b2", "a3"])
        self.assertEqual(result["verdict"], "SCREEN_INCOMPLETE")
        self.assertEqual([record["phase"] for record in records], ["start", "verdict"])
        self.assertEqual(records[-1]["verdict"], "SCREEN_INCOMPLETE")

    def test_gain_candidate_vs_wrong_baseline(self):
        math_items = [i for i in self.items if i["kind"] == "math"]
        baseline, _ = run_baseline(FakeBackend("wrong"), math_items)
        self.assertFalse(any(baseline.values()))
        with tempfile.TemporaryDirectory() as td:
            led = Ledger(Path(td) / "l.jsonl")
            result = run_candidate(spec(), FakeBackend("mixed"), math_items,
                                   baseline, led, stage1_n=3, tools=True)
        self.assertEqual(result["verdict"], "gain_candidate")
        self.assertEqual(result["verification_tier"], "fake")
        self.assertEqual(result["items_done"], len(math_items))

    def test_stage1_kill_wrong_candidate(self):
        math_items = [i for i in self.items if i["kind"] == "math"]
        baseline, _ = run_baseline(FakeBackend("mixed"), math_items, tools=True)
        result = run_candidate(spec(), FakeBackend("wrong"), math_items,
                               baseline, None, stage1_n=5)
        self.assertEqual(result["verdict"], "SCREEN_INCOMPLETE")
        self.assertLess(result["items_done"], len(math_items))

    def test_deadline_incomplete(self):
        result = run_candidate(spec(), FakeBackend("mixed"), self.items,
                               None, None, budget_s=0.01, stage1_n=3)
        self.assertEqual(result["verdict"], "SCREEN_INCOMPLETE")

    def test_gate0_reject_no_calls(self):
        backend = FakeBackend("oracle")
        bad = spec(kind="gguf-patch", tensor="blk.0.ffn_down.weight",
                   channel="up_proj", rows=[1], dose=0.5)
        result = run_candidate(bad, backend, self.items, None, None)
        self.assertEqual(result["verdict"], "gate0_reject")
        self.assertEqual(backend.calls, 0)

    def test_tool_loop_calc(self):
        baseline, _ = run_baseline(FakeBackend("wrong"), self.items)
        math_items = [i for i in self.items if i["kind"] == "math"]
        result = run_candidate(spec(name="toolcand"), FakeBackend("mixed"),
                               math_items, baseline, None, stage1_n=3, tools=True)
        self.assertEqual(result["verdict"], "gain_candidate")
        self.assertTrue(all(r["passed"] for r in result["rows"]))


class BoardTests(unittest.TestCase):
    def test_fake_excluded_from_gains(self):
        items = [i for i in load_items(FIXTURE) if i["kind"] == "math"]
        result = run_candidate(spec(), FakeBackend("mixed"), items, None, None,
                               tools=True)
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "r.json"
            rp.write_text(json.dumps(result), encoding="utf-8")
            index = build_board([rp], Path(td) / "site")
            page = (Path(td) / "site" / "index.html").read_text(encoding="utf-8")
        self.assertEqual(index["n_real"], 0)
        self.assertIn("never gains", page)


if __name__ == "__main__":
    unittest.main()
