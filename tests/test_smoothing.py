import unittest

import pandas as pd

from src.encoding import hierarchical_target_encoding


class SmoothingTest(unittest.TestCase):
    def setUp(self):
        # one reference at 24 in group (x, a), one reference at 12 in its sibling (x, b)
        self.frame = pd.DataFrame({"p": ["x"] * 3, "q": ["a", "b", "a"]})
        self.y = pd.Series([24.0, 12.0, 99.0])
        self.observed = pd.Series([True, True, False])

    def encode(self, k):
        return hierarchical_target_encoding(self.frame, self.y, self.observed, ("p", "q"), "te", k,
                                            return_level=True)

    def test_blend_with_parent(self):
        value, level = self.encode(2.0)
        parent = (36 + 2 * 18) / (2 + 2)  # level p, itself blended with the global mean 18
        self.assertAlmostEqual(value[2], (24 + 2 * parent) / (1 + 2))
        self.assertEqual(level.tolist(), [1, 1, 2])

    def test_masked_truth_is_ignored(self):
        before = self.encode(2.0)[0]
        self.y[2] = -1000.0
        pd.testing.assert_series_equal(before, self.encode(2.0)[0])


if __name__ == "__main__":
    unittest.main()
