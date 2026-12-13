"""Bakeoff integration tests."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from forgebench.__main__ import main
from forgebench.slice import load_items, slice_hash


class BakeoffTests(unittest.TestCase):
    def test_candidates_share_slice_hash_and_keep_results(self):
        fixture = Path(__file__).parent / "fixtures" / "dev-fixture.jsonl"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            config = root / "config.json"
            config.write_text(json.dumps([
                {"name": "first", "backend_mode": "mixed"},
                {"name": "second", "backend_mode": "wrong"},
            ]), encoding="utf-8")
            with patch("forgebench.__main__.slice_hash", wraps=slice_hash) as hash_slice:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(["bakeoff", "--slice", str(fixture), "--config", str(config),
                                 "--out-dir", str(root / "results")])
            self.assertEqual(code, 0)
            self.assertEqual(hash_slice.call_count, 1)
            first = json.loads((root / "results" / "first.json").read_text())
            second = json.loads((root / "results" / "second.json").read_text())
            self.assertEqual(first["slice_hash"], slice_hash(load_items(fixture)))
            self.assertEqual(second["slice_hash"], first["slice_hash"])
            self.assertEqual(first["items_done"], 10)
            self.assertEqual(second["items_done"], 10)
            self.assertNotEqual(first["outcomes"], second["outcomes"])


if __name__ == "__main__":
    unittest.main()
