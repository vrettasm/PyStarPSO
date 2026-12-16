import unittest
from copy import deepcopy

import numpy as np
from star_pso.utils.auxiliary import BlockType
from star_pso.utils.data_block import DataBlock


class TestDataBlock(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        print(">> TestDataBlock - START -")
        cls.rng = np.random.default_rng()
    # _end_def_

    @classmethod
    def tearDownClass(cls) -> None:
        print(">> TestDataBlock - FINISH -", end='\n\n')
    # _end_def_

    def test_init(self):
        """
        Check if the DataBlock validates BlockType and bounds properly.

        :return: None.
        """
        # Check if btype is valid.
        with self.assertRaises(TypeError):
            _ = DataBlock(position=0.01,
                          btype="float",
                          lower_bound=-1.0,
                          upper_bound=+1.0)

        # Check if the boundaries are correct.
        with self.assertRaises(ValueError):
            _ = DataBlock(position=0.01,
                          btype=BlockType.FLOAT,
                          lower_bound=[-1.0, +2.0],
                          upper_bound=[+1.0, -2.0])

        # Check that captured bounds are read-only.
        blk = DataBlock(position=[0.1, 0.2],
                        btype=BlockType.FLOAT,
                        lower_bound=[-1.0, -1.0],
                        upper_bound=[+1.0, +1.0])
        with self.assertRaises(ValueError):
            blk._lower_bound[0] = -5.0
    # _end_def_

    def test_set_seed(self):
        """
        Test the in-place (re)-setting of the random number generator
        and verify that existing DataBlock closures stay synchronized.
        """
        # Create a test data block BEFORE setting the seed (BINARY uses RNG in closure).
        blk = DataBlock(position=0, btype=BlockType.BINARY)

        # Set the seed.
        blk.set_seed(100)
        x1 = blk.rng.random()

        # Change the seed.
        blk.set_seed(101)
        x2 = blk.rng.random()

        # These numbers should NOT BE equal.
        self.assertNotEqual(x1, x2)

        # Change the seed back to 100.
        blk.set_seed(100)
        x3 = blk.rng.random()

        # These numbers should BE equal.
        self.assertEqual(x1, x3)

        # Verify existing closure reflects set_seed() determinism.
        blk.set_seed(42)
        seq_a = []
        for _ in range(10):
            blk.position = 0.0  # sigmoid(0.0) = 0.5 -> uses closure RNG
            seq_a.append(blk.position)

        blk.set_seed(42)
        seq_b = []
        for _ in range(10):
            blk.position = 0.0
            seq_b.append(blk.position)

        self.assertEqual(seq_a, seq_b)
    # _end_def_

    def test_position_float(self):
        """
        Test whether the FLOAT update closure returns a clipped float variable.

        :return: None.
        """
        blk = DataBlock(position=0.5,
                        btype=BlockType.FLOAT,
                        lower_bound=0.0,
                        upper_bound=1.0)

        blk.position = 0.1
        self.assertIsInstance(blk.position, float)
        self.assertAlmostEqual(blk.position, 0.6)

        # Verify captured upper and lower bounds clip properly.
        blk.position = 5.0
        self.assertEqual(blk.position, 1.0)

        blk.position = -5.0
        self.assertEqual(blk.position, 0.0)
    # _end_def_

    def test_position_integer(self):
        """
        Test whether the INTEGER update closure returns a clipped integer variable.

        :return: None.
        """
        blk = DataBlock(position=0,
                        btype=BlockType.INTEGER,
                        lower_bound=-10,
                        upper_bound=+10)

        blk.position = 2.6
        self.assertIsInstance(blk.position, int)
        self.assertEqual(blk.position, 3)

        # Verify captured upper and lower bounds clip properly.
        blk.position = 50.0
        self.assertEqual(blk.position, 10)

        blk.position = -50.0
        self.assertEqual(blk.position, -10)
    # _end_def_

    def test_position_binary(self):
        """
        Test whether the BINARY update closure returns a binary variable.

        :return: None.
        """
        blk = DataBlock(position=self.rng.integers(0, 2),
                        btype=BlockType.BINARY)

        blk.position = self.rng.random()
        self.assertIn(blk.position, (0, 1))
        self.assertIsInstance(blk.position, int)
    # _end_def_

    def test_position_categorical(self):
        """
        Test whether the CATEGORICAL update closure returns
        a vector of probabilities that sum to one, including the near-zero fallback.

        :return: None.
        """
        var_set = ["a", "b", "c"]
        n_var = len(var_set)

        blk = DataBlock(BlockType.CATEGORICAL,
                        np.full(n_var, 1.0 / n_var, dtype=float),
                        valid_set=var_set)

        blk.position = self.rng.random(n_var)
        self.assertAlmostEqual(np.sum(blk.position), 1.0)

        # Force all elements to clip to 0.0 so total <= 1e-12 triggers fallback.
        blk.position = np.full(n_var, -10.0)
        self.assertAlmostEqual(np.sum(blk.position), 1.0)
        self.assertEqual(np.count_nonzero(blk.position == 1.0), 1)
    # _end_def_

    def test_reset_position_float(self):
        """
        Test whether the FLOAT init closure returns a float within bounds.

        :return: None.
        """
        blk = DataBlock(position=self.rng.random(),
                        btype=BlockType.FLOAT,
                        lower_bound=0.0,
                        upper_bound=1.0)

        blk.reset_position()

        self.assertTrue(0.0 <= blk.position <= 1.0)
        self.assertIsInstance(blk.position, float)
    # _end_def_

    def test_reset_position_integer(self):
        """
        Test whether the INTEGER init closure returns an integer within limits.

        :return: None.
        """
        blk = DataBlock(position=self.rng.integers(-5, 5),
                        btype=BlockType.INTEGER,
                        lower_bound=-10,
                        upper_bound=+10)

        blk.reset_position()

        self.assertTrue(-10 <= blk.position <= 10)
        self.assertIsInstance(blk.position, int)
    # _end_def_

    def test_reset_position_binary(self):
        """
        Test whether the BINARY init closure returns a binary variable in (0, 1).

        :return: None.
        """
        blk = DataBlock(position=int(self.rng.integers(0, 2)),
                        btype=BlockType.BINARY)

        blk.reset_position()

        self.assertIn(blk.position, (0, 1))
        self.assertIsInstance(blk.position, int)
    # _end_def_

    def test_reset_position_categorical(self):
        """
        Test whether the CATEGORICAL init closure returns
        a fresh vector of uniform probabilities that sum to one.

        :return: None.
        """
        var_set = ["a", "b", "c"]
        n_var = len(var_set)

        blk = DataBlock(BlockType.CATEGORICAL,
                        np.full(n_var, 1.0 / n_var, dtype=float),
                        valid_set=var_set)

        blk.reset_position()
        first_reset = blk.position

        self.assertAlmostEqual(np.sum(first_reset), 1.0)

        # Mutate the array and reset again to verify a fresh copy is returned.
        first_reset[0] = 99.0
        blk.reset_position()
        self.assertAlmostEqual(np.sum(blk.position), 1.0)
        self.assertAlmostEqual(blk.position[0], 1.0 / n_var)
    # _end_def_

    def test_deepcopy_and_reset(self):
        """
        Test __deepcopy__ and full reset(new_position=...) behavior.

        :return: None.
        """
        blk = DataBlock(BlockType.FLOAT,
                        position=0.2,
                        lower_bound=-1.0,
                        upper_bound=+1.0)

        clone = deepcopy(blk)
        self.assertEqual(blk, clone)

        # Updating clone position should not affect original block.
        clone.position = 0.5
        self.assertNotEqual(blk, clone)
        self.assertAlmostEqual(blk.position, 0.2)
        self.assertAlmostEqual(clone.position, 0.7)

        # Explicit reset updates both position and best_position.
        clone.reset(new_position=-0.1)
        self.assertAlmostEqual(clone.position, -0.1)
        self.assertAlmostEqual(clone.best_position, -0.1)
    # _end_def_

    def test_equals(self):
        """
        Tests the __eq__ method of the DataBlock class.

        :return: None.
        """
        var_set = ["a", "b", "c", "d"]
        n_var = len(var_set)

        p1 = DataBlock(BlockType.FLOAT,
                       9.0,
                       lower_bound=-10.0,
                       upper_bound=+10.0)
        self.assertTrue(p1 == p1)

        p2 = DataBlock(BlockType.INTEGER,
                       1,
                       lower_bound=-3,
                       upper_bound=+3)
        self.assertTrue(p2 == p2)

        p3 = DataBlock(BlockType.CATEGORICAL,
                       np.full(n_var, 1.0 / n_var, dtype=float),
                       valid_set=var_set)
        self.assertTrue(p3 == p3)

        p4 = DataBlock(BlockType.INTEGER,
                       1,
                       lower_bound=-3,
                       upper_bound=+3)
        self.assertTrue(p4 == p4)
        self.assertTrue(p4 == p2)

        self.assertFalse(p1 == p2)
        self.assertFalse(p2 == p3)
        self.assertFalse(p3 == p1)
    # _end_def_

# _end_class_


if __name__ == '__main__':
    unittest.main()
