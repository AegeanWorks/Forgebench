"""Unit tests for entropy-triggered tree search, amnesiac repair, and STaR harvest."""
import json
import tempfile
import unittest
from pathlib import Path

from forgebench import __main__ as cli
from forgebench.backend import FakeBackend
from forgebench.ledger import Ledger
from forgebench.runner import ask_item, run_candidate
from forgebench.search import (
    AMNESIAC_SHIFT,
    branch_alternatives,
    build_amnesiac_messages,
    choose_split,
    entropy_tree_ask,
    token_entropies,
)
from forgebench.spec import EditSpec


class _ScriptedEntropyBackend:
    tier = "fake"
    deterministic = True
    model = "fake-entropy"

    def __init__(self, first_text, logprobs, completions):
        self.first_text = first_text
        self.logprobs = logprobs
        self.completions = dict(completions)
        self.calls = 0
        self.complete_prompts = []

    def chat_with_logprobs(self, messages, max_tokens=256, timeout_s=30,
                           item=None, temperature=0.0, top_logprobs=5):
        self.calls += 1
        return self.first_text, self.logprobs

    def complete(self, prompt, max_tokens=512, timeout_s=30, item=None, temperature=0.0):
        self.calls += 1
        self.complete_prompts.append(prompt)
        for token, suffix in self.completions.items():
            if prompt.endswith(token):
                return suffix
        return ""


class _ScriptedAmnesiacBackend:
    tier = "fake"
    deterministic = True
    model = "fake-amnesiac"

    def __init__(self):
        self.seen_messages = []

    def chat(self, messages, max_tokens=256, timeout_s=30, item=None, temperature=0.0):
        self.seen_messages.append([dict(m) for m in messages])
        n = len(self.seen_messages)
        if n == 1:
            return "```python\ndef add(a, b):\n    return a - b  # BUG_R0\n```"
        if n == 2:
            return "```python\ndef add(a, b):\n    return a - b - 1  # BUG_R1\n```"
        return "```python\ndef add(a, b):\n    return a + b\n```"


CODE_ITEM = {
    "id": "code-1",
    "kind": "code",
    "family": "code",
    "prompt": "Write a function add(a, b) that returns a + b.",
    "tests": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
}


class SearchAndHarvestTests(unittest.TestCase):
    def test_token_entropies_and_split_selection(self):
        logprobs = {
            "content": [
                {"token": "def ", "logprob": -0.01, "top_logprobs": [
                    {"token": "def ", "logprob": -0.01},
                    {"token": "class ", "logprob": -5.0},
                ]},
                {"token": "-", "logprob": -0.70, "top_logprobs": [
                    {"token": "-", "logprob": -0.70},
                    {"token": "+", "logprob": -0.72},
                    {"token": "*", "logprob": -0.75},
                ]},
            ]
        }
        ent = token_entropies(logprobs)
        self.assertEqual(len(ent), 2)
        self.assertLess(ent[0], 0.1)
        self.assertGreater(ent[1], 1.0)
        self.assertEqual(choose_split(ent, threshold=0.8), 1)
        self.assertIsNone(choose_split(ent, threshold=2.0))
        prefix, alts = branch_alternatives(logprobs["content"], 1, max_branches=2)
        self.assertEqual(prefix, "def ")
        self.assertEqual(alts, ["+", "*"])

    def test_entropy_tree_rescues_failed_pass1(self):
        first = "```python\ndef add(a, b):\n    return a - b\n```"
        logprobs = {
            "content": [
                {"token": "```python\ndef add(a, b):\n    return a ", "logprob": -0.01,
                 "top_logprobs": [{"token": "```python\ndef add(a, b):\n    return a ", "logprob": -0.01}]},
                {"token": "-", "logprob": -0.70, "top_logprobs": [
                    {"token": "-", "logprob": -0.70},
                    {"token": "+", "logprob": -0.71},
                    {"token": "*", "logprob": -0.72},
                ]},
                {"token": " b\n```", "logprob": -0.01,
                 "top_logprobs": [{"token": " b\n```", "logprob": -0.01}]},
            ]
        }
        backend = _ScriptedEntropyBackend(first, logprobs, {"+": " b\n```", "*": " b\n```"})
        messages = [{"role": "user", "content": CODE_ITEM["prompt"]}]
        text, branches = entropy_tree_ask(
            backend, CODE_ITEM, messages, deadline=1e12, per_item_timeout_s=5.0,
            max_branches=3, threshold=0.8)
        self.assertIn("a + b", text)
        self.assertEqual(branches, 1)

    def test_amnesiac_repair_drops_broken_code_on_round2(self):
        backend = _ScriptedAmnesiacBackend()
        text, _tc, repairs = ask_item(
            backend, CODE_ITEM, tools=False, repair_rounds=2, deadline=1e12,
            per_item_timeout_s=5.0, amnesiac_repair=True)
        self.assertEqual(repairs, 2)
        self.assertIn("a + b", text)
        # Round 2 (call index 2) must be a clean history with NO prior assistant code
        r2_msgs = backend.seen_messages[2]
        self.assertFalse(any(m["role"] == "assistant" for m in r2_msgs))
        joined = "\n".join(m["content"] for m in r2_msgs)
        self.assertNotIn("BUG_R0", joined)
        self.assertNotIn("BUG_R1", joined)
        self.assertIn(AMNESIAC_SHIFT[:20], joined)

    def test_build_amnesiac_messages_does_not_leak_ground_truth_tests(self):
        msgs = build_amnesiac_messages(CODE_ITEM, "AssertionError")
        joined = "\n".join(m["content"] for m in msgs)
        self.assertNotIn("assert add(2, 3) == 5", joined)
        self.assertIn("AssertionError", joined)

    def test_concurrency_rejects_entropy_and_amnesiac(self):
        spec = EditSpec(name="test", kind="none", model_id="fake")
        backend = FakeBackend("code-oracle")
        with self.assertRaises(ValueError):
            run_candidate(spec, backend, [CODE_ITEM], {"code-1": False}, None,
                          entropy_branches=2, concurrency=2)
        with self.assertRaises(ValueError):
            run_candidate(spec, backend, [CODE_ITEM], {"code-1": False}, None,
                          repair_rounds=2, amnesiac_repair=True, concurrency=2)

    def test_harvest_writes_preference_pairs(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        slice_path = Path(tmp.name) / "slice.jsonl"
        out_path = Path(tmp.name) / "pairs.jsonl"
        slice_path.write_text(json.dumps(CODE_ITEM) + "\n", encoding="utf-8")

        backend = _ScriptedAmnesiacBackend()
        from forgebench.search import harvest_pairs
        summary = harvest_pairs(
            backend, [CODE_ITEM], out_path, repair_rounds=2, amnesiac_repair=True,
            entropy_branches=0, budget_s=30.0, per_item_timeout_s=5.0)
        self.assertEqual(summary["harvested"], 1)
        lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertIn("BUG_R0", lines[0]["rejected"])
        self.assertIn("a + b", lines[0]["chosen"])
        self.assertEqual(lines[0]["method"], "amnesiac-repair")

    def test_stacked_entropy_then_amnesiac_fallback(self):
        from forgebench.runner import grade_item

        class _StackedBackend(_ScriptedEntropyBackend):
            def __init__(self):
                super().__init__(
                    "```python\ndef add(a, b):\n    return a - b\n```",
                    {"content": [
                        {"token": "```python\ndef add(a, b):\n    return a ", "logprob": -0.01,
                         "top_logprobs": [{"token": "```python\ndef add(a, b):\n    return a ", "logprob": -0.01}]},
                        {"token": "-", "logprob": -0.70, "top_logprobs": [
                            {"token": "-", "logprob": -0.70},
                            {"token": "*", "logprob": -0.71},
                            {"token": "/", "logprob": -0.72},
                        ]},
                    ]},
                    {"*": " b\n```", "/": " b\n```"},
                )
                self.amnesiac_calls = 0
                self.seen_amnesiac = []

            def chat(self, messages, max_tokens=256, timeout_s=30, item=None, temperature=0.0):
                self.amnesiac_calls += 1
                self.seen_amnesiac.append([dict(m) for m in messages])
                return "```python\ndef add(a, b):\n    return a + b\n```"

        backend = _StackedBackend()
        row = grade_item(
            backend, CODE_ITEM, tools=False, repair_rounds=1, deadline=1e12,
            per_item_timeout_s=5.0, amnesiac_repair=True, entropy_branches=2,
            entropy_threshold=0.8)
        self.assertTrue(row["passed"])
        self.assertEqual(row["branches"], 2)
        self.assertEqual(row["repairs"], 1)
        self.assertEqual(backend.amnesiac_calls, 1)
        self.assertFalse(any(m["role"] == "assistant" for m in backend.seen_amnesiac[0]))


if __name__ == "__main__":
    unittest.main()
