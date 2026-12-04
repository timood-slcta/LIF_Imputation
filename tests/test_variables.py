import unittest

import pandas as pd

from src.encoding import make_features


class VariableTypeTest(unittest.TestCase):
    def test_numeric_kept_and_excluded_removed(self):
        frame = pd.DataFrame({"npp": ["a", "b"], "a": [1, 2], "htot": [10.0, 12.0], "ir5": [0.1, 0.2],
                              "v": [1.0, 2.0], "is_ref_1": [1, 0], "zp": [272, 267], "troph_r": [9.1, 3.3],
                              "r": [0.0, 0.3], "w": [39.0, 88.0], "ess": [3, 24]})
        X = make_features(frame, "v", "is_ref_1", "no_encoding")
        self.assertEqual(sorted(X.columns), ["troph_r", "zp"])


if __name__ == "__main__":
    unittest.main()
