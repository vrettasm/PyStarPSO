import unittest
import numpy as np
from scipy.spatial.distance import cdist
from star_pso.utils.auxiliary import (nb_cdist,
                                      cost_function,
                                      nb_clip_item, pareto_front,
                                      linear_rank_probabilities)

class TestAuxiliary(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        print(">> TestAuxiliary - START -")
    # _end_def_

    @classmethod
    def tearDownClass(cls) -> None:
        print(">> TestAuxiliary - FINISH -", end='\n\n')
    # _end_def_

    def test_nb_clip(self) -> None:
        """
        Check if nb_clip does the right job.

        :return: None.
        """

        # Create a test variable.
        x_test_lower = nb_clip_item(x_new=-1.0,
                                    lower_limit=0.0,
                                    upper_limit=1.0)

        # Check if the lower limit is satisfied.
        self.assertEqual(x_test_lower, 0.0,
                         msg="Lower limit failed.")

        # Create a test variable.
        x_test_upper = nb_clip_item(x_new=2.0,
                                    lower_limit=0.0,
                                    upper_limit=1.0)

        # Check if the upper limit is satisfied.
        self.assertEqual(x_test_upper, 1.0,
                         msg="Upper limit failed.")
    # _end_def_

    def test_cost_function_max(self) -> None:
        """
        Check the default behavior of the cost_function decorator.
        """

        @cost_function
        def func_1(num):
            return num
        # _end_def_

        # Test variable.
        x = 1

        # Get the result from the function call.
        result_x = func_1(x)

        # Here x == f(x).
        self.assertEqual(x, result_x["f_value"])
    # _end_def_

    def test_cost_function_min(self) -> None:
        """
        Check the minimize=True, behavior of the cost_function decorator.
        """
        @cost_function(minimize=True)
        def func_2(num):
            return num
        # _end_def_

        # Test variable.
        y = 1

        # Get the result from the function call.
        result_y = func_2(y)

        # Here y == -f(y).
        self.assertEqual(y, -result_y["f_value"])
    # _end_def_

    def test_linear_rank_probabilities(self) -> None:
        """
        Check the behavior of the linear_rank_probabilities function.
        We check for the correct type, the positive value and whether
        the sum of the probabilities sums to 1.0

        :return: None.
        """
        # Test input is integer.
        with self.assertRaises(TypeError):
            _ = linear_rank_probabilities(2.3)
        # _end_with_

        # Test input is positive.
        with self.assertRaises(ValueError):
            _ = linear_rank_probabilities(-10)
        # _end_with_

        # Get the probabilities for p_size=10.
        probs, probs_sum = linear_rank_probabilities(10)

        # Test that the probs_sum is equal to 1.0.
        self.assertAlmostEqual(probs_sum, 1.0, places=3)
    # _end_def_

    def test_pareto_front(self) -> None:
        """
        Make sure that the input to the pareto_front is a 2D array.
        """
        # Test input is 1D.
        with self.assertRaises(RuntimeError):
            _ = pareto_front(np.random.randn(10))

        # Test input is 3D.
        with self.assertRaises(RuntimeError):
            _ = pareto_front(np.random.randn(10, 5, 5))

        # Test the shape of the return array.
        x_points = pareto_front(np.random.randn(40, 3))

        # Make sure the returned points have the
        # same number of columns.
        self.assertTrue(x_points.shape[1] == 3)
    # _end_def_

    def test_nb_cdist(self) -> None:
        """
        Check the behavior of the nb_cdist function.

        :return: None.
        """
        # Generate a random array.
        xa = np.random.randn(40, 3)

        # Use scipy cdist as reference values.
        k_ref = cdist(xa, xa, "euclidean")

        # New implementation.
        k_new = nb_cdist(xa)

        # Get their absolute difference.
        diff_x = np.sum(np.abs(k_ref - k_new))

        # They should be close enough.
        self.assertAlmostEqual(diff_x, 0.0, places=8)
    # _end_def_

    def test_nb_cdist_normal(self) -> None:
        """
        Check the behavior of the nb_cdist(..., scaled=True) function.

        :return: None.
        """
        # Generate a random array.
        xa = np.random.randn(40, 3)

        # Normalize the array BEFORE call cdist.
        col_max = np.abs(xa).max(axis=0)
        col_max = np.where(col_max == 0, 1.0, col_max)
        xa_norm = xa / col_max

        # Use scipy cdist as reference values.
        k_ref = cdist(xa_norm, xa_norm, "euclidean")

        # New implementation (with scaled=True).
        k_new = nb_cdist(xa, scaled=True)

        # Get their absolute difference.
        diff_x = np.sum(np.abs(k_ref - k_new))

        # They should be close enough.
        self.assertAlmostEqual(diff_x, 0.0, places=8)
    # _end_def_

# _end_class_


if __name__ == '__main__':
    unittest.main()
