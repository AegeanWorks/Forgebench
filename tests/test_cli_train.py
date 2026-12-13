import unittest

from forgebench.__main__ import build_parser


class TrainCliTests(unittest.TestCase):
    def test_defaults(self):
        args = build_parser().parse_args(
            ["train", "--model", "m", "--data", "d", "--out", "o"])
        self.assertEqual(args.fn.__name__, "cmd_train")
        self.assertTrue(args.gradient_checkpointing)
        self.assertTrue(args.bucket_by_length)
        self.assertTrue(args.merge_model)
        self.assertEqual(args.threads, 12)
        self.assertEqual(args.save_every, 5)
        self.assertEqual(args.device, "cpu")

    def test_flags(self):
        args = build_parser().parse_args(
            ["train", "--model", "m", "--data", "d", "--out", "o",
             "--no-gradient-checkpointing", "--no-bucket-by-length",
             "--max-steps", "5", "--device", "dml", "--no-merge-model"])
        self.assertFalse(args.gradient_checkpointing)
        self.assertFalse(args.bucket_by_length)
        self.assertEqual(args.max_steps, 5)
        self.assertEqual(args.device, "dml")
        self.assertFalse(args.merge_model)


if __name__ == "__main__":
    unittest.main()