"""Sampled-majority (self-consistency) runner tests."""
import unittest
from pathlib import Path

from forgebench.backend import FakeBackend
from forgebench.runner import run_baseline, run_candidate
from forgebench.slice import load_items
from forgebench.spec import EditSpec

ROOT = Path(__file__).resolve().parent.parent


class MajorityTests(unittest.TestCase):
    def test_majority_gain(self):
        items = [i for i in load_items(str(ROOT / "tests" / "fixtures" / "dev-fixture.jsonl"))
                 if i["kind"] == "math"]
        baseline, _ = run_baseline(FakeBackend("wrong"), items)
        spec = EditSpec.from_dict({"name": "maj", "kind": "none",
                                   "model_id": "test-model",
                                   "meta": {"method": "majority4"}})
        result = run_candidate(spec, FakeBackend("oracle"), items, baseline, None,
                               stage1_n=3, majority_k=4)
        self.assertEqual(result["verdict"], "gain_candidate")
        self.assertEqual(result["division"], "sampled-majority")
        self.assertTrue(all(r["samples"] >= 3 for r in result["rows"]))


if __name__ == "__main__":
    unittest.main()