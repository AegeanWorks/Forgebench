"""ForgeBench v1 tests: pipeline, gates, stats, grading, tools, board."""
import json
import tempfile
import unittest
from pathlib import Path

from forgebench.backend import FakeBackend
from forgebench.board import build_board
from forgebench.grade import grade_code, grade_reasoning, safe_calc
from forgebench.ledger import Ledger
from forgebench.runner import run_baseline, run_candidate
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


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.items = load_items(FIXTURE)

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