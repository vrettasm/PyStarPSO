"""
Description:

    This module includes the GenericPSO class which models the interface
    of a specific particle swarm optimization model or engine. It provides
    the common variables and functionalities that all PSO models should share.

    - J. Kennedy and R. Eberhart (1995). "Particle Swarm Optimization".
      In Proceedings of IEEE International Conference on Neural Networks.
      vol. 4. pp. 1942–1948. doi:10.1109/ICNN.1995.488968.

    - R. Mendes and J. Kennedy and J. Neves (2004). "The fully informed
      particle swarm: simpler, maybe better". In IEEE Transactions on
      Evolutionary Computation, vol. 8, no. 3, pp. 204-210, June 2004,
      doi: 10.1109/TEVC.2004.826074.

Author:
    Michail D. Vrettas, PhD

Email:
    michail.vrettas@gmail.com

Metadata:
    License: GPL-3
"""

from os import cpu_count
from copy import deepcopy
from functools import partial
from operator import attrgetter
from math import inf, fabs, isclose
from collections import defaultdict
from typing import Callable, Optional

# Third party imports.
import numpy as np
from numpy import argmax as np_argmax
from numpy.typing import ArrayLike, NDArray
from numpy.random import default_rng, Generator

# Third party imports.
from joblib import Parallel, delayed

# Custom code imports.
from star_pso.engines import logger
from star_pso.utils import VOptions
from star_pso.utils.run_config import RunConfig
from star_pso.population.swarm import Swarm, SwarmParticle
from star_pso.utils.auxiliary import (SpecialMode,
                                      linear_rank_probabilities,
                                      nb_median_euclidean_distance,
                                      nb_clip_item, nb_cdist, time_it)

# Public interface.
__all__ = ["GenericPSO"]

def _normalize_bound(bound: ArrayLike, n_cols: int, name: str) -> NDArray[np.float64]:
    """
    Convert and validate a scalar or one-dimensional bound array.

    Scalar bounds are expanded to an array containing 'n_cols' identical values.
    One-dimensional bounds are accepted when they contain exactly 'n_cols' elements.
    The returned array is a contiguous NumPy array of type 'float64'.

    :param bound: A scalar value or a one-dimensional array-like object containing
                  one bound for each column.
    :param n_cols: The required number of columns, and therefore the required length
                   of the normalized bound array.
    :param name: Name of the bound used in error messages, such as 'lower_bound', or
                 'upper_bound'.
    :return: A contiguous one-dimensional array with shape (n_cols,) and dtype float.
    """
    # Ensure bounds are NDArrays.
    values: NDArray = np.asarray(bound, dtype=float)

    # Check if bound is scalar.
    if values.ndim == 0:
        values = np.full(n_cols, values.item(), dtype=float)

    # Check if it has the correct size.
    elif values.ndim == 1 and values.size == n_cols:
        values = np.ascontiguousarray(values, dtype=float)

    # From here raise an error.
    else:
        raise ValueError(f"{name} must be a scalar or an array with shape ({n_cols},),"
                         f"got shape {values.shape}.")
    # _end_if_

    # Sanity check. Reject both infinity and NaN.
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    # _end_if_

    # Return normalized array.
    return values
# _end_def_


class GenericPSO:
    """
    Description:

        GenericPSO class models the interface of a specific particle swarm
        optimization model or engine. It provides the common variables and
        functionalities that all PSO models should share.

        - J. Kennedy and R. Eberhart (1995). "Particle Swarm Optimization".
          In Proceedings of IEEE International Conference on Neural Networks.
          vol. 4. pp. 1942–1948. doi:10.1109/ICNN.1995.488968.

        - R. Mendes and J. Kennedy and J. Neves (2004). "The fully informed
          particle swarm: simpler, maybe better". In IEEE Transactions on
          Evolutionary Computation, vol. 8, no. 3, pp. 204-210, June 2004,
          doi: 10.1109/TEVC.2004.826074.

    """

    # Auxiliary constant.
    NUMPY_EPS: float = np.finfo(float).eps
    """
    Declare a constant eps for the whole class.
    """

    MAX_CPUs: int = 1 if not cpu_count() else cpu_count()
    """
    Set the maximum number of CPUs (at least one).
    """

    # Object variables.
    __slots__ = ("_swarm", "_velocities", "_objective_func", "_upper_bound",
                 "_lower_bound", "_stats", "_items", "_f_evals", "_n_cpus",
                 "_n_rows", "_n_cols", "_special_mode", "_iteration",
                 "_allow_parameters_to_update", "_rng")

    def __init__(self, initial_swarm: Swarm, obj_func: Callable,
                 lower_bound: ArrayLike, upper_bound: ArrayLike,
                 copy: bool = False, n_cpus: int = None) -> None:
        """
        Default initializer of the GenericPSO class.

        :param initial_swarm: list of the initial population of particles.

        :param obj_func: callable objective function.

        :param lower_bound: lower search space bound.

        :param upper_bound: upper search space bound.

        :param copy: if True it will create a separate (deep) copy of the
                     initial swarm.

        :param n_cpus: number of requested CPUs for the optimization process.
        """
        # Get the swarm population.
        self._swarm = deepcopy(initial_swarm) if copy else initial_swarm

        # Number of particles.
        self._n_rows: int = len(self._swarm)

        # Size (length) of particle.
        self._n_cols: int = len(self._swarm[0])

        # Make sure the fitness function is indeed callable.
        if not callable(obj_func):
            raise TypeError(f"{self.__class__.__name__}: "
                            f"Objective function is not callable.")
        # _end_if_

        # Get the objective function.
        self._objective_func: Callable = obj_func

        # Lower bounds check.
        self._lower_bound: NDArray = _normalize_bound(lower_bound,
                                                      self._n_cols,
                                                      "LowerBound")
        # Upper bounds check.
        self._upper_bound: NDArray = _normalize_bound(upper_bound,
                                                      self._n_cols,
                                                      "UpperBound")
        # Check if the boundaries are set correctly.
        if np.any(self._lower_bound > self._upper_bound):
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Lower and Upper bounds are set incorrectly.")

        # Get the number of requested CPUs.
        if n_cpus is None:

            # This is the default option.
            self._n_cpus: int = max(1, GenericPSO.MAX_CPUs-1)
        else:

            # Assign the  requested number, making sure we have
            # enough CPUs and the value entered has the correct
            # type.
            self._n_cpus: int = max(1, min(GenericPSO.MAX_CPUs-1, int(n_cpus)))
        # _end_if_

        # Log the number of CPUs.
        logger.debug("%s uses %s CPUs.", self.__class__.__name__, self.n_cpus)

        # Dictionary with statistics.
        self._stats: dict = defaultdict(list)

        # Initialize instance-level Random Number Generator.
        self._rng: Generator = default_rng()

        # Placeholder.
        self._items = None

        # Set velocities to None.
        self._velocities = None

        # Set the function evaluation counter to zero.
        self._f_evals: int = 0

        # Set the special mode to Normal.
        self._special_mode = SpecialMode.NORMAL

        # Set the iteration counter to zero.
        self._iteration: int = 0

        # Set the flag to True.
        self._allow_parameters_to_update: bool = True

        # Log the object initialization.
        logger.debug("%s initialization complete.", self.__class__.__name__)
    # _end_def_

    @property
    def n_cols(self) -> int:
        """
        Accessor (getter) of the number of columns of the swarm matrix
        (i.e. size of particle).

        :return: the n_cols value.
        """
        return self._n_cols
    # _end_def_

    @property
    def n_rows(self) -> int:
        """
        Accessor (getter) of the number of rows of the swarm matrix
        (i.e. number of particles).

        :return: the n_rows value.
        """
        return self._n_rows
    # _end_def_

    @property
    def n_cpus(self) -> int:
        """
        Accessor (getter) of the number of CPUs we will use.

        :return: the n_cpus value.
        """
        return self._n_cpus
    # _end_def_

    def enable_parameters_update(self) -> None:
        """
        Set the _allow_parameters_to_update to True.

        :return: None
        """
        # Set the flag to True.
        self._allow_parameters_to_update = True

        # Log enable of the flag.
        logger.debug("%s enabled parameters update.", self.__class__.__name__)
    # _end_def_

    def disable_parameters_update(self) -> None:
        """
        Set the _allow_parameters_to_update to False.

        :return: None
        """
        # Set the flag to False.
        self._allow_parameters_to_update = False

        # Log disable of the flag.
        logger.debug("%s disabled parameters update.", self.__class__.__name__)
    # _end_def_

    @property
    def rng(self) -> Generator:
        """
        Accessor of the instance Random Number Generator.
        """
        return self._rng
    # _end_def_

    def set_seed(self, new_seed=None) -> None:
        """
        Sets a new seed for the random number generator.

        :param new_seed: New seed value (default=None).

        :return: None.
        """
        # Re-initialize the class variable.
        self._rng = default_rng(seed=new_seed)

        # Log the new seed event.
        logger.debug("%s random generator has a new seed.", self.__class__.__name__)
    # _end_def_

    @staticmethod
    def fully_informed(population: list[SwarmParticle],
                       idx: Optional[ArrayLike] = None,
                       use_best: bool = False) -> NDArray:
        """
        Uses the input population and computes a weighted average position
        according to the linear ranking of the particles. Those with higher
        function value also have bigger weight in the calculation.

        :param population: list of particles which we want to consider in the
                           calculation of the fully informed best position.

        :param idx: (optional) index of the particle in the population that
                    we want to consider for the calculation of the weighted
                    best position.

        :param use_best: if True it will use the best_position of each particle
                         to estimate the new weighted best position. False means
                         that only the current position is used.

        :return: the weighted best position 'w_best' (as NumPy array).
        """
        # Check if we pass array with indices.
        if idx is None:
            # Default action: all the population is considered.
            local_population: list[SwarmParticle] = population
        else:
            # Otherwise, we use only some of the population.
            local_population: list[SwarmParticle] = [
                population[i] for i in idx
            ]

        if use_best:
            # Pre-bind the key function.
            get_key = attrgetter("best_value")

            # Extract the best positions and convert
            # to NumPy array, with 'C' order style.
            all_positions: NDArray = np.array([
                item.best_position
                for item in sorted(local_population, key=get_key)
            ], order="C")
        else:
            # Pre-bind the key function.
            get_key = attrgetter("value")

            # Extract the positions and convert
            # to NumPy array, with 'C' order style.
            all_positions: NDArray = np.array([
                item.position
                for item in sorted(local_population, key=get_key)
            ], order="C")

        # Get the size of the population.
        pop_size: int = len(all_positions)

        # Compute the probabilities.
        p_weights, p_weights_sum = linear_rank_probabilities(pop_size)

        # Return the "weighted average" best position.
        # Ensure the division never fails.
        return (p_weights @ all_positions) / (p_weights_sum
                                              if p_weights_sum != 0.0 else 1.0)
    # _end_def_

    @property
    def iteration(self) -> int:
        """
        Accessor (getter) of the iteration parameter.

        :return: the iteration value.
        """
        return self._iteration
    # _end_def_

    @iteration.setter
    def iteration(self, value: int) -> None:
        """
        Accessor (setter) of the iteration value.

        :param value: (int).
        """
        # Check for correct type and allow only the non-negative values.
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Iteration value should be non-negative int: {value}.")

        # Update the iteration value.
        self._iteration = value
    # _end_def_

    @property
    def lower_bound(self) -> NDArray:
        """
        Accessor method that returns the lower bound value(s).

        :return: (NumPy array).
        """
        return self._lower_bound
    # _end_def_

    @property
    def upper_bound(self) -> NDArray:
        """
        Accessor method that returns the upper bound value(s).

        :return: (NumPy array).
        """
        return self._upper_bound
    # _end_def_

    @property
    def velocities(self) -> NDArray:
        """
        Accessor method that returns the velocity values.

        :return: (NumPy array).
        """
        return self._velocities
    # _end_def_

    @property
    def f_evals(self) -> int:
        """
        Accessor method that returns the value of the f_eval.

        :return: (int) the counted number of function evaluations.
        """
        return self._f_evals
    # _end_def_

    @property
    def stats(self) -> dict:
        """
        Accessor method that returns the 'stats' dictionary.

        :return: the dictionary with the statistics from the run.
        """
        return self._stats
    # _end_def_

    @property
    def items(self) -> list | tuple:
        """
        Accessor (getter) of the _items placeholder container.

        :return: _items (if any).
        """
        return self._items
    # _end_def_

    @property
    def swarm(self) -> Swarm:
        """
        Accessor of the swarm.

        :return: the reference the swarm.
        """
        return self._swarm
    # _end_def_

    def _get_typed_positions(self) -> list | NDArray:
        """
        Extracts the positions from the swarm and returns them
        in their correct type according to the setting of the
        algorithm.

        :return: the particle positions (as list or ndarray).
        """
        # Local copy of special mode.
        mode: int = self._special_mode

        # Compute the boolean flag.
        use_array: bool = mode in (SpecialMode.CATEGORICAL,
                                   SpecialMode.NORMAL)

        # Compute the correct type of positions. Ensuring a copy
        # is made when returning a list so in-place sampling does
        # not mutate the swarm's internal state.
        positions: list | NDArray = (
            self._swarm.positions_as_array()
            if use_array else [
                deepcopy(p.position) for p in self._swarm.population
            ]
        )

        # Compute the boolean flag.
        should_sample: bool = (
            mode == SpecialMode.CATEGORICAL
            if use_array else self._swarm.has_categorical
        )

        # Check if we need a sample.
        if should_sample:
            self._items["sample_random_values"](positions)

        # Return the positions.
        return positions
    # _end_def_

    @staticmethod
    def _dispatch_worker(func: Callable, x_position: NDArray, iteration: int) -> dict:
        """
        Stateless worker that executes the objective function.

        :param func: the objective function.
        :param x_position: the position of the objective function.
        :param iteration: the iteration number.

        :return: the result of the objective function (a dict).
        """
        return func(x_position, it=iteration)
    # _end_def_

    def evaluate_function(self, parallel_mode: bool = False,
                          backend: str = "threads") -> tuple[float, bool]:
        """
        Evaluate all the particles of the input list with the custom objective
        function. The parallel_mode is optional.

        :param parallel_mode: (bool) enables parallel computation of the objective
                              function. Default is False (serial execution).

        :param backend: backend for the parallel Joblib ('threads' or 'processes').

        :return: the max function value and the found solution flag.
        """
        # Extract the correct type positions.
        positions = self._get_typed_positions()

        # Local copy of iteration variable.
        current_iter: int = self._iteration

        # Check the 'parallel_mode' flag.
        if parallel_mode:

            # Evaluate the particles in parallel mode.
            f_evaluation = Parallel(n_jobs=self.n_cpus, prefer=backend, batch_size="auto")(
                delayed(GenericPSO._dispatch_worker)(self._objective_func, x, current_iter)
                for x in positions
            )
        else:
            # Make a local copy of the objective function and use the partial function to
            # fix the current iteration.
            partial_func: Callable = partial(self._objective_func, it=current_iter)

            # Evaluate all the particles in serial mode.
            f_evaluation = [
                partial_func(x) for x in positions
            ]
        # _end_if_

        # Flag to indicate if a solution has been found.
        found_solution: bool = False

        # Initialize f_max.
        f_max: float = -inf

        # Initialize the optimal position.
        x_opt: NDArray = None

        # Stores the function values.
        fx_array: NDArray = np.empty(self.n_rows, dtype=float)

        # Update all particles with their new objective function values.
        for n, (p, x_pos, result) in enumerate(zip(self._swarm.population,
                                                   positions, f_evaluation)):
            # Extract the n-th function value.
            f_value: float = result["f_value"]

            # Attach the function value to each particle.
            p.value = f_value

            # Update the found solution.
            found_solution |= result["solution_is_found"]

            # Update the statistics.
            fx_array[n] = f_value

            # Update f_max value.
            if f_value > f_max:
                f_max = f_value
                x_opt = x_pos
        # _end_for_

        # Guard against all-NaN evaluations.
        if x_opt is None:
            raise RuntimeError(f"{self.__class__.__name__}: "
                               f"All particles evaluated to NaN.")
        # _end_if_

        # Store the function values as ndarray.
        self._stats["f_values"].append(fx_array)

        # Store a copy of the optimal sample position.
        self._stats["x_opt"].append(deepcopy(x_opt))

        # Store the f_max of this iteration.
        self._stats["f_opt"].append(f_max)

        # Update the counter of function evaluations.
        self._f_evals += self._swarm.size

        # Update local best for consistent results.
        self._swarm.update_local_best()

        # Return the tuple.
        return float(f_max), found_solution
    # _end_def_

    def clear_all(self) -> None:
        """
        Clears the stats dictionary and the f_eval counter.

        :return: None.
        """
        # Clear statistics.
        self._stats.clear()

        # Clear function counter.
        self._f_evals = 0

        # Log the clearing.
        logger.debug(
            "%s 'f_eval_counter' and 'stats' dictionary have been cleared.",
            self.__class__.__name__)
    # _end_def_

    def get_optimal_values(self) -> tuple:
        """
        Iterates through the stats to find the best recorded
        position from all the iterations.

        :return: a tuple with the optimal particle position,
                 its function value and the iteration it was
                 found.
        """
        # Sanity check.
        if not self._stats["f_opt"]:
            raise RuntimeError(f"{self.__class__.__name__}: "
                               f"No optimization statistics available. "
                               f"Call run() first.")
        # _end_if_

        # Find the index of the maximum value.
        i_opt: int = np_argmax(self._stats["f_opt"])

        # Get the maximum of the f_opt.
        f_opt: float = self._stats["f_opt"][i_opt]

        # Get the corresponding x_opt.
        x_opt: NDArray = self._stats["x_opt"][i_opt]

        # Cast the output explicitly to int, float.
        return int(i_opt), float(f_opt), x_opt
    # _end_def_

    def reset_all(self) -> None:
        """
        Resets the particle positions, velocities,
        and clears the statistics dictionary.

        Since the various implementations may vary
        this method could be overwritten.

        :return: None.
        """
        # First generate random velocities.
        self.generate_random_velocities()

        # Second generate random positions.
        self.generate_random_positions(reset=True)

        # Reset the iterations counter.
        self._iteration = 0

        # Clear all data.
        self.clear_all()
    # _end_def_

    def generate_random_velocities(self) -> None:
        """
        Generate a population of random velocities for the particles.
        Each different class that inherits from here should know how
        to implement it.

        :return: None.
        """
        raise NotImplementedError(f"{self.__class__.__name__}: "
                                  f"You should implement this method!")
    # _end_def_

    def generate_random_positions(self, reset: bool = False) -> None:
        """
        Generate a population of random positions for the particles.
        Each different class that inherits from here should know how
        to implement it.

        :param reset: if True, also resets historical best positions
                      and values.
        :return: None.
        """
        raise NotImplementedError(f"{self.__class__.__name__}: "
                                  f"You should implement this method!")
    # _end_def_

    def neighborhood_best(self, num_neighbors: int) -> list[NDArray]:
        """
        For each particle in the swarm, finds the 'n' closest neighbors
        (distance-wise) and computes the local best neighborhood position.

        :param num_neighbors: number of neighbors to consider.

        :return: a container with the neighborhood best positions.
        """
        # Extract the swarms positions as array.
        x_pos: NDArray = self.swarm.positions_as_array()

        # Compute the pairwise distances.
        pairwise_dists: NDArray = nb_cdist(x_pos, scaled=True)

        # Extract variables.
        n: int = pairwise_dists.shape[0]
        k: int = num_neighbors

        # Exclude each particle itself
        # (even when other particles share its position).
        np.fill_diagonal(pairwise_dists, np.inf)

        # Select the k nearest indices per row;
        # (their order here is unspecified).
        candidates = np.argpartition(pairwise_dists,
                                     kth=k - 1, axis=1)[:, :k]

        # Order only those 'k' candidates by distance.
        rows = np.arange(n)[:, None]
        order = np.argsort(pairwise_dists[rows, candidates], axis=1)
        neighbors = candidates[rows, order]

        # Local copy of fully_informed function.
        _fipso = partial(GenericPSO.fully_informed,
                         population=self.swarm.population,
                         use_best=True)

        # Go through each row of the x_sorted matrix and for each
        # particle  compute it's best neighborhood  position as a
        # weighted average of their best positions, weighted with
        # their linear ranked probabilities.
        return [_fipso(idx=row) for row in neighbors]
    # _end_def_

    def get_local_best_positions(self, operating_mode: str = "g_best") -> NDArray:
        """
        This method uses the swarm's population and the current operating mode,
        from the VOptions tuple, to calculate the local best positions.

        :param operating_mode: the operating mode of the algorithm. The default
                               value is set to be the 'g_best' because it works
                               with all the PSO implementations.

        :return: the local best positions (as NumPy array).
        """
        # Size of the population.
        swarm_size: int = self.swarm.size

        # Ensure lower case.
        operating_mode: str = operating_mode.lower()

        # Get the global best.
        if operating_mode == "fipso":
            # Compute a weighted average from all the positions of the
            # swarm, according to their linear ranking of fitness value.
            l_best = swarm_size * [GenericPSO.fully_informed(self.swarm.population)]

        elif operating_mode == "multimodal":
            # Get the (local) neighborhood's best particles.
            l_best = self.neighborhood_best(num_neighbors=4)

        elif operating_mode == "g_best":
            # Get the (global) swarm's best particle position.
            l_best = swarm_size * [self.swarm.best_particle().position]

        else:
            raise ValueError(f"Unknown operating mode: {operating_mode}."
                             f" Use 'fipso', 'multimodal' or 'g_best'")
        # Return as numpy array.
        return np.array(l_best)
    # _end_def_

    def update_velocities(self, params: VOptions) -> None:
        """
        Performs the update on the velocity equations.

        :param params: VOptions tuple with the PSO options.

        :return: None.
        """
        # Extract the shape of the velocities array.
        v_shape: tuple = self._velocities.shape

        # Get the local best positions (for the social attractor).
        l_best: NDArray = self.get_local_best_positions(params.mode)

        # Extract the current positions.
        x_current: NDArray = self.swarm.positions_as_array()

        # Extract the best (historical) positions.
        x_best: NDArray = self.swarm.best_positions_as_array()

        # Update the new velocity equations (in-place).
        self._velocities *= params.w0

        # Cognitive component: U(0, c1).
        rand_c1: NDArray = self.rng.uniform(0.0,
                                            params.c1,
                                            size=v_shape)

        # Subtract cognitive: (x_best - x_current).
        diff_cognitive: NDArray = np.subtract(x_best,
                                              x_current,
                                              dtype=np.float64)
        # Multiply in-place.
        diff_cognitive *= rand_c1

        # Update the new velocity equations (in-place).
        self._velocities += diff_cognitive

        # Social component: U(0, c2).
        rand_c2: NDArray = self.rng.uniform(0.0,
                                            params.c2,
                                            size=v_shape)

        # Subtract social: (l_best - x_current).
        diff_social: NDArray = np.subtract(l_best,
                                           x_current,
                                           dtype=np.float64)
        # Multiply in-place.
        diff_social *= rand_c2

        # Final update the new velocity equations (in-place).
        self._velocities += diff_social
    # _end_def_

    def update_positions(self) -> None:
        """
        Updates the positions of the particles in the swarm.

        :return: None.
        """
        raise NotImplementedError(f"{self.__class__.__name__}: "
                                  f"You should implement this method!")
    # _end_def_

    def calculate_spread(self) -> float:
        """
        Calculates a spread measure for the particle positions
        using the normalized median Euclidean distance.

        A value close to '0' indicates the swarm is converging
        to a single value. On the contrary a value close to '1'
        indicates the swarm is still  spread around the search
        space.

        :return: an estimated measure (float) for the spread of
                 the particles.
        """
        # Extract the positions in a 2D numpy array.
        positions = self.swarm.positions_as_array()

        # Normalized median Euclidean distance.
        return nb_median_euclidean_distance(positions, normal=True)
    # _end_def_

    def adapt_velocity_parameters(self, options: dict) -> bool:
        """
        Provides a very basic adapt mechanism for the PSO update
        velocity parameters. It can be used as a placeholder for
        more advanced techniques.

        :param options: (dict) contains the previous estimates of
                        the PSO parameters.

        :return: True if the update happened, False otherwise.
        """
        # Initialize the return parameter.
        have_been_updated: bool = False

        # For the moment hardcode the min/max
        # values of the c1 and c2 parameters.
        c_min, c_max = 0.1, 2.5

        # Get an estimate of the particles' spread ensuring its range
        # is in [0, 1] and use it as the current inertia weight.
        wt: float = nb_clip_item(self.calculate_spread(),
                                 0.0, 1.0)

        # Get the previous values of the parameters.
        w0: float = options["w0"]
        c1: float = options["c1"]
        c2: float = options["c2"]

        # To reduce "noise effects" we allow the update only if the
        # new inertia parameter "wt" differs more than ~5% from the
        # previous one "w0".
        if fabs(wt - w0) > 0.05:

            # Update the cognitive and social parameters.
            if wt > w0:
                # If the inertia weight has increased,
                # then adapt the c1 / c2 coefficients.
                c1 *= 1.1
                c2 *= 0.9
            else:
                # If the inertia weight has decreased,
                # then adapt the c1 / c2 coefficients.
                c1 *= 0.9
                c2 *= 1.1
            # _end_if_

            # Ensure the updated c1 / c2 values stay within their bounds.
            c1 = nb_clip_item(c1, c_min, c_max)
            c2 = nb_clip_item(c2, c_min, c_max)

            # Update the dictionary.
            options["w0"] = wt
            options["c1"] = c1
            options["c2"] = c2

            # Store the updated parameters.
            self._stats["inertia_w"].append(wt)
            self._stats["cogntv_c1"].append(c1)
            self._stats["social_c2"].append(c2)

            # Change the return value.
            have_been_updated = True

            # Log the update.
            logger.debug("%s parameters have been updated.",
                         self.__class__.__name__)
        # _end_if_

        return have_been_updated
    # _end_def_

    @time_it
    def run(self, config: Optional[RunConfig] = None) -> None:
        """
        Main method of the GenericPSO class that implements
        the optimization routine.

        :param config: (RunConfig) Configuration object.

        :return: None.
        """
        # Initialize the configuration parameters.
        config = config or RunConfig()

        # Check if resetting the swarm is requested.
        if config.reset_swarm:
            self.reset_all()

            # Log the reset.
            logger.warning("%s has been reset.", self.__class__.__name__)
        # _end_if_

        if config.options is None:
            # Set default values of the simplified version.
            options: dict = {"w0": 0.70, "c1": 1.50, "c2": 1.50,
                             "mode": "g_best"}
        else:
            # Extract the options locally.
            options: dict = config.options
        # _end_if_

        # Make sure the selected PSO allows the update
        # of the model parameters.
        adapt_params: bool = config.adapt_params &\
                             self._allow_parameters_to_update

        # Convert options dict to VOptions.
        params = VOptions(**options)

        # Get the function values before optimization.
        f_opt, _ = self.evaluate_function(config.parallel)

        # Log the initial f_optimal value.
        logger.info("Initial f_optimal = %.4f", f_opt)

        # Local variable to display information on the screen.
        # To avoid cluttering the screen we print info only 10
        # times regardless of the total number of iterations.
        its_time_to_print = config.max_it // 10 if config.max_it > 10 else 2

        # Counter for consecutive iterations within f_tol.
        stagnation_count: int = 0

        # Repeat for 'max_it' times.
        for i in range(config.max_it):
            # Update the iteration.
            self._iteration = i

            # First update the velocity equations.
            self.update_velocities(params)

            # Then update the positions in the swarm.
            self.update_positions()

            # Calculate the new function values.
            f_new, found_solution = self.evaluate_function(config.parallel)

            # Check if we want to print output.
            if config.verbose and (i % its_time_to_print) == 0:
                # Log the f_optimal at the current iteration.
                logger.info("Iteration: %5d -> f_optimal = %.4f", i + 1, f_new)
            # _end_if_

            # Check for the maximum function evaluations.
            if config.f_max_eval is not None and\
                    self._f_evals >= config.f_max_eval:
                # Update optimal function.
                f_opt = f_new

                # Log the exit message.
                logger.warning(
                    "%s reached the maximum function evaluations at iteration %d",
                    self.__class__.__name__, i + 1)
                break
            # _end_if_

            # Check for termination.
            if found_solution:
                # Update optimal function.
                f_opt = f_new

                # Log the warning message.
                logger.warning("%s found a solution at iteration %d",
                               self.__class__.__name__, i + 1)
                break
            # _end_if_

            # Check for convergence (with patience).
            if config.f_tol is not None:

                # Check if the consecutive values are close.
                if isclose(f_new, f_opt, abs_tol=config.f_tol):
                    # Increase counter by one.
                    stagnation_count += 1
                else:
                    # Reset counter to zero.
                    stagnation_count = 0

                # Only if stagnation is True exit.
                if stagnation_count >= config.f_tol_patience:
                    # Update optimal function.
                    f_opt = f_new

                    # Log the warning message.
                    logger.warning(
                        "%s converged in %d iterations (no improvement > %.2e for %d steps).",
                        self.__class__.__name__, i + 1, config.f_tol, config.f_tol_patience
                    )

                    # Early exit.
                    break
            # _end_if_

            # Check for adapting the parameters.
            if adapt_params and (i % 10) == 0:
                # Make a copy of the parameters.
                dict_options = params._asdict()

                # Try to perform the update.
                if self.adapt_velocity_parameters(dict_options):
                    # If the update was successful convert the new
                    # parameters to VOptions for the next iteration.
                    params = VOptions(**dict_options)
            # _end_if_

            # Update optimal function for next iteration.
            f_opt = f_new
        # _end_for_

        # Display an information message.
        print(f"Final f_optimal = {f_opt:.4f}")
    # _end_def_

    def __call__(self, config: Optional[RunConfig] = None) -> None:
        """
        Wrapper of the run() method.
        """
        return self.run(config)
    # _end_def_

# _end_class_
