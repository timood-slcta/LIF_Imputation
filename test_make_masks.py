import unittest

import pandas as pd

from make_masks import check_masks, generate_masks


class MaskRuleTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"npp": ["a"] * 4 + ["b"], "ess": ["1"] * 5, "dimess_2": ["PB"] * 5})
        self.complete = pd.Series([True, True, False, True, True])

    def test_one_reference_per_group_and_rotation(self):
        masks = generate_masks(self.frame, self.complete, 9, 1)
        check_masks(self.frame, masks)
        self.assertTrue(masks.iloc[4].eq(1).all())  # singleton stays complete
        self.assertTrue(masks.iloc[2].eq(0).all())  # incomplete tree never preferred
        self.assertEqual(masks.iloc[:4, :3].sum(axis=1).tolist(), [1, 1, 0, 1])

    def test_reproducible(self):
        pd.testing.assert_frame_equal(generate_masks(self.frame, self.complete, 6, 7),
                                      generate_masks(self.frame, self.complete, 6, 7))


if __name__ == "__main__":
    unittest.main()
