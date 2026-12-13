import unittest
from forgebench.training import _bucket_order

class BucketOrderTests(unittest.TestCase):
    def test_sorts_by_length(self):
        encoded = [([1, 2, 3], []), ([1], []), ([1, 2], [])]
        self.assertEqual(_bucket_order([0, 1, 2], encoded), [1, 2, 0])

if __name__ == "__main__":
    unittest.main()