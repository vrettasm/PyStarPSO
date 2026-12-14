import unittest
import numpy as np

from star_pso.population.swarm import Swarm
from star_pso.utils.run_config import RunConfig
from star_pso.population.particle import Particle
from star_pso.utils.auxiliary import cost_function
from star_pso.engines.integer_pso import IntegerPSO



@cost_function(minimize=True)
def fun_sum_abs(x: np.ndarray, **kwargs) -> tuple[float, bool]:
    """
    The cost function to test the Integer_PSO algorithm is
    simply the sum(abs()) that sums the absolute values of
    the input vector (array).

    :param x: the input array we want to test.

    :param kwargs: keyword arguments (added for compatibility,
                   please DO NOT remove, otherwise the code will
                   fail)

    :return: the output of the function evaluation along with
             the bool flag that indicates that a solution has
             been found.
    """
    # Compute the function value.
    f_value = np.sum(np.abs(x))

    # Condition for termination.
    # If the sum of all elements is '0' we stop.
    solution_found = f_value == 0.0

    # Return the solution tuple.
    return f_value, solution_found
# _end_def_


class TestIntegerPSO(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Set a seed for reproducible initial population.
        _SEED = 1821

        # Random number generator.
        rng = np.random.default_rng(_SEED)

        # Define the number of optimizing variables.
        n_dim = 15

        # Define the number of particles.
        n_par = 60

        # Sample the initial points randomly.
        x_t0 = rng.integers(low=-100, high=100, endpoint=True, size=(n_par, n_dim))

        # Initial population.
        cls.swarm_t0 = Swarm([Particle(x) for x in x_t0])
    # _end_def_

    def test_run(self):
        """
        Test the run() method.
        """
        # Create the IntegerPSO object that will perform the optimization.
        test_pso = IntegerPSO(initial_swarm = TestIntegerPSO.swarm_t0,
                              obj_func = fun_sum_abs,
                              copy = True, x_min = -100, x_max = +100)

        # Fix the seed (for reproducibility).
        test_pso.set_seed(2026)

        # Run the PSO.
        test_pso.run(config=RunConfig(max_it=100,
                                      options={"w0": 0.70, "c1": 1.50, "c2": 1.50, "mode": "fipso"},
                                      reset_swarm=False, verbose=False, adapt_params=False))

        # Get the optimal solution from the PSO.
        _, f_opt, _ = test_pso.get_optimal_values()

        # This assumes the optimization was successful.
        self.assertEqual(0.0, f_opt)
    # _end_def_

# _end_class_


if __name__ == '__main__':
    unittest.main()
