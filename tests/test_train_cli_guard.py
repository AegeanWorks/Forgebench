import io
import sys
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace

from forgebench.__main__ import cmd_train


class TrainCliGuardTest(unittest.TestCase):
    def test_missing_model_is_rejected_with_why_and_fix(self):
        err = io.StringIO()
        args = SimpleNamespace(model="no/such/model", data="no/such.jsonl")
        with redirect_stderr(err):
            code = cmd_train(args)
        self.assertEqual(code, 2)
        self.assertIn("Why:", err.getvalue())
        self.assertIn("Fix:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
