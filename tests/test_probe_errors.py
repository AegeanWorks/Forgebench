"""Per-item probe-error isolation tests."""
import unittest
from pathlib import Path

from forgebench.backend import BackendError, FakeBackend
from forgebench.runner import run_baseline, run_candidate
from forgebench.slice import load_items
from forgebench.spec import EditSpec

ROOT = Path(__file__).resolve().parent.parent


class FlakyBackend(FakeBackend):
    def chat(self, messages, max_tokens=256, timeout_s=30, item=None, temperature=0.0):
        if item and item.get("id") == "fx-math-2":
            raise BackendError("http backend failed: timed out")
        return super().chat(messages, max_tokens=max_tokens,
                            timeout_s=timeout_s, item=item, temperature=temperature)


class ProbeErrorTests(unittest.TestCase):
    def test_item_error_isolated(self):
        items = [i for i in load_items(str(ROOT / "tests" / "fixtures" / "dev-fixture.jsonl"))
                 if i["kind"] == "math"]
        outcomes, meta = run_baseline(FlakyBackend("oracle"), items, tools=True)
        self.assertEqual(meta["probe_errors"], 1)
        self.assertEqual(meta["probe_error_ids"], ["fx-math-2"])
        self.assertFalse(outcomes["fx-math-2"])
        self.assertEqual(len(outcomes), len(items))

    def test_candidate_error_isolated(self):
        items = [i for i in load_items(str(ROOT / "tests" / "fixtures" / "dev-fixture.jsonl"))
                 if i["kind"] == "math"]
        spec = EditSpec.from_dict({"name": "flaky", "kind": "none", "model_id": "t"})
        result = run_candidate(spec, FlakyBackend("oracle"), items, None, None, tools=True)
        self.assertEqual(result["probe_errors"], 1)
        self.assertEqual(result["items_done"], len(items))


if __name__ == "__main__":
    unittest.main()