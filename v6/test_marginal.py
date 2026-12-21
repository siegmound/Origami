import unittest
import numpy as np
from marginal import marginal
from runtime6 import WIDTHS


class BudgetTests(unittest.TestCase):
    def test_constant_score(self):
        for size in (1, 17, 1000):
            for x in (0, 100, 16000):
                np.testing.assert_array_equal(marginal(np.full(size,x,"u2")), np.ones(size,"u1"))

    def test_extreme_outlier(self):
        labels = marginal(np.array([1,1,1,1,16000], "u2"))
        np.testing.assert_array_equal(labels, [0,0,0,0,3])

    def test_equal_budget(self):
        rng = np.random.default_rng(20261221)
        for size in range(1,180):
            scores = rng.integers(11000,13500,size=size,dtype="u2")
            tags = marginal(scores)
            self.assertEqual(np.bincount(tags,minlength=4)@WIDTHS, 4*size)
            # Every full promotion has a nonnegative expected improvement
            # compared with assigning four bits uniformly in this experiment.
            loss = (scores.astype("u4")<<16).view("f4").astype(float)
            self.assertLessEqual(np.dot(loss,4.**(4-np.array(WIDTHS)[tags])),loss.sum()*(1+1e-8))


if __name__ == "__main__":
    unittest.main()
