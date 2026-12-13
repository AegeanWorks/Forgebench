import unittest

from forgebench.training import _checkpoint_file, _should_save, _window_starts


class TrainingCheckpointTests(unittest.TestCase):
    def test_save_boundaries(self):
        self.assertTrue(_should_save(10, 10))
        self.assertTrue(_should_save(20, 10))
        self.assertFalse(_should_save(11, 10))
        self.assertFalse(_should_save(1, 0))

    def test_window_starts(self):
        self.assertEqual(list(_window_starts(10, 4)), [0, 4, 8])
        self.assertEqual(list(_window_starts(10, 4, 4)), [4, 8])
        self.assertEqual(len(list(_window_starts(616, 8))), 77)
        self.assertEqual(list(_window_starts(8, 8, 8)), [])

    def test_checkpoint_filename(self):
        self.assertEqual(_checkpoint_file("runs/ft15-fast-630").name, "checkpoint.pt")


if __name__ == "__main__":
    unittest.main()
from forgebench.training import _bucket_order