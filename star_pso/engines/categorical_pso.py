"""
Description:

    This module includes a simplified variant of the original ICPSO algorithm
    as described in:

    - Strasser, S., Goodman, R., Sheppard, J., et al. "A new discrete particle
      swarm optimization algorithm", Proceedings of 2016 Genetic and Evolutionary
      Computation Conference (GECCO) 16, ACM Press, Denver, Colorado, USA, pp. 53-60.

Author:
    Michail D. Vrettas, PhD

Email:
    michail.vrettas@gmail.com

Metadata:
    License: GPL-3
"""
from copy import deepcopy
from typing import Any, Callable
from collections import defaultdict

import numpy as np
from numpy.typing import NDArray
from numpy import subtract as np_subtract

from star_pso.utils import VOptions
from star_pso.engines.generic_pso import GenericPSO
from star_pso.utils.auxiliary import (fast_sum, SpecialMode,
                                      nb_median_kl_divergence)

# Public interface.
__all__ = ["CategoricalPSO"]


class CategoricalPSO(GenericPSO):
    """
    Description:

    This implements a simplified variant of the original ICPSO algorithm as described in:

    - Strasser, S., Goodman, R., Sheppard, J., et al. "A new discrete particle swarm
      optimization algorithm", Proceedings of 2016 Genetic and Evolutionary Computation
      Conference (GECCO) 16, ACM Press, Denver, Colorado, USA, pp. 53-60.
    """

    # Local slots.
    __slots__ = ("_valid_sets", "_size_of_sets")

    def __init__(self, variable_sets: list, permutation_mode: bool = False,
                 **kwargs) -> None:
        """
        Default initializer of the CategoricalPSO class.

        :param variable_sets: this is list with the sets
                              (one for each optimization variable).

        :param permutation_mode: (bool) if True it will sample
                                 permutations of the valid sets.
        """

        # First call the super initializer.
        # - NB: The lower and upper bounds
        # - are set ONLY for compatibility.
        super().__init__(lower_bound=0.0,
                         upper_bound=1.0, **kwargs)

        # Local copy of the variable sets.
        self._valid_sets = deepcopy(variable_sets)

        # Precompute the sizes once..
        self._size_of_sets: tuple[int, ...] = tuple(
            len(k) for k in self._valid_sets
        )

        # First we declare the velocities to be
        # an [n_rows x n_cols] array of objects.
        self._velocities: NDArray = np.empty(shape=(self.n_rows,
                                                    self.n_cols),
                                             dtype=object)
        # Call the random velocity generator.
        self.generate_random_velocities()

        # Assign the correct local sample method
        # according to the permutation mode flag.
        self._items: dict[str, Callable[[list[Any]], None]] = {
            "sample_random_values": (
                self.sample_permutation_values
                if permutation_mode else self.sample_categorical_values
            )
        }

        # Set the special mode to Categorical.
        self._special_mode = SpecialMode.CATEGORICAL
    # _end_def_

    @property
    def size_of_sets(self) -> tuple[int, ...]:
        """
        Return the precomputed sizes of the valid sets.

        :return: a tuple[int] with the sizes.
        """
        return self._size_of_sets
    # _end_def_

    def generate_random_velocities(self) -> None:
        """
        Generates random uniform velocities
        for the categorical variable positions.

        :return: None.
        """
        # Get the length of each set.
        size_k = self.size_of_sets

        # Cache the random function locally.
        sample_uniform = self.rng.uniform

        # Cache the split function locally.
        split_array = np.split

        # Generate all random vectors for this column
        # as a list of arrays.
        for j in range(self.n_cols):
            # Get the current size.
            current_size = size_k[j]

            # Draw all the random values in one call.
            random_sample = sample_uniform(low=-0.5, high=0.5,
                                           size=self.n_rows*current_size)
            # Split them for each row.
            column_data = split_array(random_sample,
                                      self.n_rows)

            # Assign the list of arrays to the object column.
            self._velocities[:, j] = column_data
    # _end_def_

    def generate_random_positions(self, reset: bool = False) -> None:
        """
        Generate the population of particles positions
        by setting their probabilities to 1/L (for all
        possible L states).

        :return: None.
        """
        # Precompute a single row template based on column sizes.
        row_template: list[NDArray] = [
            np.ones(size_k) / size_k for size_k in self.size_of_sets
        ]

        # Build independent position arrays for each particle.
        new_positions: list[NDArray] = [
            np.array([vec.copy() for vec in row_template], dtype=object)
            for _ in range(self.n_rows)
        ]

        # Check the flag.
        if reset:
            # Reset current positions, best positions, and values.
            self.swarm.reset_positions(new_positions)
        else:
            # Assign only the new positions in the swarm.
            self.swarm.set_positions(new_positions)
    # _end_def_

    def sample_categorical_values(self, positions: list) -> None:
        """
        Samples an actual categorical position based on
        particle's probabilities and valid set for each
        particle position in the swarm.

        :return: None.
        """
        # Local copy of the valid sets.
        local_sets = self._valid_sets

        # Cache the random function locally.
        choose_randomly = self.rng.choice

        # Loop over all positions.
        for x_pos in positions:

            # Each position is sampled according to its
            # particle probabilities and its valid set.
            for j, (probs_j, set_j) in enumerate(zip(x_pos, local_sets)):

                # Sample an item according to its probability.
                # WARNING: shuffle option MUST be set to False!
                x_pos[j] = choose_randomly(set_j, p=probs_j,
                                           shuffle=False)
    # _end_def_

    def sample_permutation_values(self, positions: list) -> None:
        """
        Samples a permutation from a given set of variables.
        It is used in problems like the 'Traveling Salesman'.

        It is assumed that all particle variables have the
        same valid set of values.

        :return: None.
        """
        # Local copy of the valid sets.
        local_sets = self._valid_sets

        # Create a range of values.
        random_index: NDArray = np.arange(self.n_cols, dtype=int)

        # Shuffle in place. This is used to avoid introducing
        # biasing by using always the same order of blocks to
        # select first their categorical sample value.
        self.rng.shuffle(random_index)

        # Loop over all positions.
        for x_pos in positions:

            # Auxiliary set.
            exclude_idx = set()

            # Scan the particle using the random index.
            for j in random_index:
                # Get the j-th element.
                xj = x_pos[j]

                # Reference of the j-th set.
                set_j = local_sets[j]

                # Sort in reverse order from high to low.
                for k in xj.argsort()[::-1]:
                    # Continue until we find the first
                    # unused element of the valid set.
                    if k not in exclude_idx:
                        # Assign the element in
                        # the position[i, j].
                        x_pos[j] = set_j[k]

                        # Update the set() with
                        # the excluded indexes.
                        exclude_idx.add(k)

                        # Break the internal loop.
                        break
        # _end_for_
    # _end_def_

    def update_velocities(self, params: VOptions) -> None:
        """
        Performs the update on the velocity equations.

        :param params: VOptions tuple with the PSO options.

        :return: None.
        """
        # Get the shape of the velocity array.
        arr_shape: tuple = (self.n_rows, self.n_cols)

        # Pre-sample the cognitive coefficients.
        cogntv: NDArray = self.rng.uniform(0, params.c1, size=arr_shape)

        # Pre-sample the social coefficients.
        social: NDArray = self.rng.uniform(0, params.c2, size=arr_shape)

        # Get the global best.
        if params.mode.lower() == "fipso":

            # In the fully informed case we compute a weighted average
            # from all the positions of the swarm.
            g_best = GenericPSO.fully_informed(self.swarm.population)

            # Finally normalize them to
            # account for probabilities.
            for i in range(self.n_cols):
                g_best[i] /= fast_sum(g_best[i])

        elif params.mode.lower() == "g_best":

            # Get the (global) swarm's best particle position.
            g_best = self.swarm.best_particle().position
        else:
            raise ValueError(f"Unknown operating mode: {params.mode}. "
                             f"Use 'fipso' or 'g_best'")
        # _end_if_

        # Inertia weight parameter.
        w: float = params.w0

        # Local copy of clip function.
        np_clip = np.clip

        for i, (particle_i, c1, c2) in enumerate(zip(self.swarm.population,
                                                     cogntv, social)):
            # Get the i-th particle's position.
            x_i = particle_i.position

            # Get the personal best position.
            p_best = particle_i.best_position

            # Update all velocities.
            for j, (xk, vk) in enumerate(zip(x_i, self._velocities[i])):
                # NOTE: Because 'vk' is passed by reference,
                # updating the equations in three steps will
                # not create a new array thus all operations
                # will happen in place.
                vk *= w
                vk += c1[j] * np_subtract(p_best[j], xk)
                vk += c2[j] * np_subtract(g_best[j], xk)

                # Ensure the velocities are within limits.
                np_clip(vk, -0.5, 0.5, out=vk)
    # _end_def_

    def update_positions(self) -> None:
        """
        Updates the positions of the particles in the swarm.

        :return: None.
        """
        # Local copy of clip function.
        np_clip = np.clip

        # Update all particle positions.
        for particle, v_upd in zip(self.swarm.population,
                                   self._velocities):
            # Process each position separately.
            for x_j, v_j in zip(particle.position, v_upd):
                # NOTE:  All operations happen inplace to avoid
                # reallocating memory and provide some speed up
                # to the update process.
                x_j += v_j

                # Ensure the values stay within limits.
                np_clip(x_j, 0.0, 1.0, out=x_j)

                # Ensure there will be at least one
                # element with positive probability.
                if np.abs(x_j).max() < 1.0e-8:
                    # Select a random position from the particle's length.
                    random_position: int = self.rng.integers(len(x_j))

                    # Set it to one.
                    x_j[random_position] = 1.0
                # _end_if_

                # Normalize to account for probabilities.
                x_j /= fast_sum(x_j)
        # _end_for_
    # _end_def_

    def calculate_spread(self) -> float:
        """
        Calculates a spread measure for the particle positions
        using the (normalized) median KL divergence.

        A value close to '0' indicates the swarm is converging
        to a single value. On the contrary a value close to '1'
        indicates the swarm is still spread around the search
        space.

        :return: an estimated measure (float) for the spread of
                 the particles.
        """
        # Extract the positions in a 2D numpy array.
        positions = np.array([
            p.position for p in self.swarm.population
        ], dtype=object)

        # Feature data holder.
        field: dict = defaultdict(list)

        # Extract the data for each
        # feature block separately.
        for particle in positions:
            for i, data_block in enumerate(particle):
                field[i].append(data_block)
        # _end_for_

        # Preallocate a vector (one for each field).
        per_field: NDArray = np.empty(len(field))

        # Calculate the spread per field.
        for n, data in field.items():

            # Convert the data to array.
            data_array = np.array(data)

            # Make sure it has two dimensions.
            if data_array.ndim == 1:
                data_array = data_array[:, np.newaxis]

            # Categorical data array is already in 2D.
            per_field[n] = nb_median_kl_divergence(data_array,
                                                   normal=True)
        # _end_for_

        # Return the median value of all fields.
        return np.median(per_field).item()
    # _end_def_

# _end_class_
